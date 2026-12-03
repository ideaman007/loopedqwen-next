"""vLLM V1 Hybrid (GDN + QSA + 4-Stream HC + 512-Expert FP8 MoE) model for Looped `qwen4_exp`.

Key capabilities for H200 Stage 2 RLVR & Phase 5 Evaluation:
  1. **Zero Base-Weight Duplication (`0 GB` extra VRAM):** Extra core passes `p = 1..T-1` share
     the exact frozen `120.6 GiB` FP8 `experts`, `shared_expert`, `hc`, and base projections of
     pass-0 layers `core_start..core_end-1` by reference, while allocating distinct
     `{prefix}.loop_pass_{p}.layers.{lid}` V1 Hybrid (GDN + QSA) cache entries per pass!
  2. **Co-Resident `<5 ms` In-Place Adapter Updates (`reload_loop_adapter_inplace`):**
     Updates all `PreFoldedFourStreamEntry`, `PreFoldedGroupedCrossPassMixer`, and `SlicedLoRALinear`
     buffers via `.copy_()` in-place — preserving `2x H200` `TP=2` HBM residency and captured CUDA Graphs!
  3. **Bit-Exact `T=1` Stock & `T=3 + LoopCD-Hidden` (`omega=0.15, ref="prev"`) Modes:**
     Controlled via `VLLM_LOOPED_NUM_PASSES`, `VLLM_LOOPED_CD_OMEGA`, and `VLLM_LOOPED_CKPT`.
"""

from __future__ import annotations

import gc
import inspect
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import safetensors.torch as st_torch
import torch
from torch import nn

from .layers import (
    FusedCrossPassMixerGroup,
    PreFoldedFourStreamEntry,
    PreFoldedGroupedCrossPassMixer,
    SlicedLoRALinear,
    SlicedTopKRouter,
    fold_lora_pair_tp,
    merge_lora_slices_into_linear_,
    env_flag,
    rms_match_fp32,
)


@dataclass
class VllmLoopNextRuntimeConfig:
    ckpt_path: Optional[str] = None
    num_passes: int = 3
    max_trained_passes: int = 4
    core_start: int = 16
    core_end: int = 32
    hc_count: int = 4
    hidden_size: int = 2560
    entry_rank: int = 128
    mixer_rank: int = 128
    mixer_layers: Tuple[int, ...] = (19, 23, 27, 31)
    mixer_source: str = "layer_tap"  # "layer_tap" | "core_exit"
    s_hat_mode: str = "rms_match"  # "rms_match" | "mul_ref_rms"
    lora_rank: int = 16
    lora_alpha: float = 32.0
    coda_lora_rank: int = 16
    coda_lora_layers: int = 16
    gate_lora_rank: int = 0
    coda_gate_lora_rank: int = 0
    per_pass_conditioning: bool = True
    fp32_lora_eval: bool = False
    loop_cd_omega: float = 0.15
    loop_cd_ref: str = "first"
    loop_cd_rms_match: bool = True
    loop_cd_rms_mode: str = "per_stream"  # "per_stream" | "global"
    delta_rms_match: bool = False
    control_t1: bool = False
    # Inference-only fast paths (same math up to fp32/bf16 rounding). Each can be disabled with its
    # environment switch, e.g. `VLLM_LOOPED_FUSED_MIXERS=0`, to fall back to the reference code path.
    fused_mixers: bool = True  # VLLM_LOOPED_FUSED_MIXERS
    fused_entry: bool = True  # VLLM_LOOPED_FUSED_ENTRY
    stacked_lora: bool = True  # VLLM_LOOPED_STACKED_LORA
    # Merge the coda (post-loop) LoRAs + router LoRA into the base bf16 weights at load time. Coda layers are
    # not shared with any other pass, so this is exact up to one bf16 rounding of the merged weight. Costs:
    # the adapter can no longer be hot-reloaded in place (`reload_loop_adapter_inplace` raises). Off by default
    # for direct controller users (RLVR hot reload); `resolve_vllm_loop_config` turns it on for vLLM serving.
    merge_coda_lora: bool = False  # VLLM_LOOPED_MERGE_CODA_LORA (serving default: on)

    @property
    def max_trained_slot(self) -> int:
        return max(0, self.max_trained_passes - 2)


def resolve_vllm_ckpt_spec(ckpt_spec: Optional[str]) -> Tuple[Optional[str], Optional[Path]]:
    """Resolve local file/dir or HuggingFace Hub spec (`org/repo:file.safetensors` or `org/repo`)."""
    raw = (ckpt_spec or "").strip()
    if not raw or raw.lower() in ("none", "zero", "off", "false", "0"):
        return None, None
    cand = Path(raw).expanduser()
    if cand.is_file():
        mp = cand.with_suffix(".json")
        return str(cand.resolve()), (mp.resolve() if mp.is_file() else None)
    if cand.is_dir():
        pref = cand / "ckpt_final.safetensors"
        if pref.is_file():
            mp = pref.with_suffix(".json")
            return str(pref.resolve()), (mp.resolve() if mp.is_file() else None)
        sfs = sorted(cand.glob("*.safetensors"))
        if len(sfs) == 1:
            mp = sfs[0].with_suffix(".json")
            return str(sfs[0].resolve()), (mp.resolve() if mp.is_file() else None)

    repo_id: Optional[str] = None
    ckpt_rel: Optional[str] = None
    if ":" in raw and not cand.exists():
        repo_id, ckpt_rel = raw.split(":", 1)
    elif "/" in raw and not raw.endswith(".safetensors") and not cand.exists() and len(raw.split("/")) == 2:
        repo_id, ckpt_rel = raw, "ckpt_final.safetensors"

    if repo_id and ckpt_rel:
        from huggingface_hub import hf_hub_download

        local_ckpt = Path(hf_hub_download(repo_id=repo_id, filename=ckpt_rel))
        meta_path: Optional[Path] = None
        if ckpt_rel.endswith(".safetensors"):
            meta_rel = ckpt_rel[: -len(".safetensors")] + ".json"
            try:
                meta_path = Path(hf_hub_download(repo_id=repo_id, filename=meta_rel))
            except Exception:
                sib = local_ckpt.with_suffix(".json")
                meta_path = sib if sib.is_file() else None
        return str(local_ckpt), meta_path

    mp = cand.with_suffix(".json")
    return raw, (mp if mp.is_file() else None)


def _normalize_vllm_ckpt_tensors(
    raw_tensors: Dict[str, torch.Tensor], rcfg: VllmLoopNextRuntimeConfig
) -> Dict[str, torch.Tensor]:
    """Accept both `looped-qwen4-exp-v1` and `alesha-pro` `version: 3` (`core_steps.*` / `coda.*`) state dicts."""
    if not any(k.startswith("core_steps.") or k.startswith("coda.") for k in raw_tensors):
        return raw_tensors

    out: Dict[str, torch.Tensor] = {}
    hc = int(rcfg.hc_count)
    hd = int(rcfg.hidden_size)
    cs = int(rcfg.core_start)
    ce = int(rcfg.core_end)

    for k, t in raw_tensors.items():
        if k.startswith("dflash_bridges."):
            continue
        if k in ("workspace_entry.entry_a", "workspace_entry.entry_b"):
            out[k] = t.float().contiguous()
        elif k in ("workspace_entry.norm_a.weight", "workspace_entry.norm_s.weight"):
            out[k] = (t.float().reshape(hc, hd) - 1.0).contiguous()
        elif k in ("workspace_entry.g_state_base", "workspace_entry.g_mix_base"):
            out[k] = t.float().reshape(hc, hd).contiguous()
        elif k in (
            "workspace_entry.g_state_pass",
            "workspace_entry.g_state_rem",
            "workspace_entry.g_mix_pass",
            "workspace_entry.g_mix_rem",
        ):
            out[k] = t.float().reshape(-1, hc, hd).contiguous()
        elif k.startswith("core_steps."):
            parts = k.split(".")
            lid = cs + int(parts[1])
            kind = parts[2]
            rest = ".".join(parts[3:])
            if kind == "mixer":
                pfx = f"cross_pass_mixers.{lid}."
                if rest == "norm.weight":
                    out[pfx + rest] = (t.float().reshape(hc, hd) - 1.0).contiguous()
                elif rest in ("mix_a", "mix_b"):
                    out[pfx + rest] = t.float().contiguous()
                elif rest in ("gamma", "delta_kappa"):
                    out[pfx + rest] = t.float().reshape(hc, hd).contiguous()
                elif rest in ("gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"):
                    out[pfx + rest] = t.float().reshape(-1, hc, hd).contiguous()
                else:
                    out[pfx + rest] = t
            elif kind == "layer":
                if rest.startswith("mlp.gate."):
                    leaf = rest[len("mlp.gate.") :]
                    out[f"layers.{lid}.mlp.gate.lora_proj.{leaf}"] = t.float().contiguous()
                else:
                    out[f"layers.{lid}.{rest}"] = t.float().contiguous()
        elif k.startswith("coda."):
            parts = k.split(".")
            lid = ce + int(parts[1])
            rest = ".".join(parts[2:])
            if rest.startswith("mlp.gate."):
                leaf = rest[len("mlp.gate.") :]
                out[f"layers.{lid}.mlp.gate.lora_proj.{leaf}"] = t.float().contiguous()
            else:
                out[f"layers.{lid}.{rest}"] = t.float().contiguous()
        else:
            out[k] = t
    return out


DEFAULT_VLLM_HF_CKPT = "sliderforthewin/Looped-Qwen3.8-Flash-Next:ckpt_final.safetensors"


def resolve_vllm_loop_config(hf_cfg) -> VllmLoopNextRuntimeConfig:
    text_cfg = getattr(hf_cfg, "text_config", hf_cfg)
    raw = (
        getattr(hf_cfg, "looped_qwen_next", None)
        or getattr(text_cfg, "looped_qwen_next", None)
        or getattr(hf_cfg, "looped_qwen", None)
        or getattr(text_cfg, "looped_qwen", None)
        or {}
    )
    if not isinstance(raw, dict):
        raw = dict(raw)

    env_ckpt = os.environ.get("VLLM_LOOPED_CKPT")
    if env_ckpt is not None and env_ckpt.strip():
        raw_ckpt = env_ckpt.strip()
    elif "ckpt_path" in raw and raw["ckpt_path"] is not None:
        raw_ckpt = str(raw["ckpt_path"]).strip()
    else:
        raw_ckpt = DEFAULT_VLLM_HF_CKPT
    ckpt_path, meta_path = resolve_vllm_ckpt_spec(raw_ckpt)
    meta: dict = {}
    if meta_path and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    has_nested = "loop_config" in meta
    lc = dict(meta["loop_config"] if has_nested else meta)

    is_v3_schema = bool(
        meta.get("version") == 3
        or lc.get("version") == 3
        or "lora_moe_router" in lc
        or "router_lora_rank" in lc
        or (lc.get("mode") == "gated_workspace" and "mixer_layers" not in lc)
    )
    if is_v3_schema:
        cs_v3 = int(lc.get("core_start", 16))
        ce_v3 = int(lc.get("core_end", 32))
        lc.setdefault("mixer_layers", tuple(range(cs_v3, ce_v3)))
        lc.setdefault("mixer_source", "core_exit")
        lc.setdefault("s_hat_mode", "mul_ref_rms")
        lc.setdefault("loop_cd_rms_mode", "global")
        lc.setdefault("loop_cd_ref", str(lc.get("loop_cd_ref", "prev")))
        lc.setdefault("loop_cd_omega", float(lc.get("loop_cd_omega", 0.0)))
        lc.setdefault("coda_lora_layers", int(lc.get("coda_lora_layers", 8)))
        lc.setdefault("coda_lora_rank", int(lc.get("coda_lora_rank", lc.get("lora_rank", 16))))
        lc.setdefault("entry_rank", int(lc.get("entry_rank", lc.get("mixer_rank", 128))))
        if lc.get("lora_moe_router") or lc.get("router_lora_rank", 0):
            rg = int(lc.get("router_lora_rank") or lc.get("lora_rank", 16))
            lc.setdefault("gate_lora_rank", rg)
            lc.setdefault("coda_gate_lora_rank", int(lc.get("coda_router_lora_rank", rg)))
        if "max_trained_passes" not in lc:
            raw_tmax = meta.get("T_max", lc.get("T_max", lc.get("t_max")))
            lc["max_trained_passes"] = (
                int(raw_tmax) if raw_tmax is not None else (int(lc.get("max_passes", 8)) + 1)
            )

    lc.update({k: v for k, v in raw.items() if k != "ckpt_path"})

    env_ctrl = os.environ.get("VLLM_LOOPED_CONTROL_T1", "").strip()
    control_t1 = (
        (env_ctrl.lower() in ("1", "true", "yes", "on"))
        if env_ctrl
        else bool(raw.get("control_t1", lc.get("control_t1", False)))
    )
    env_drms = os.environ.get("VLLM_LOOPED_DELTA_RMS_MATCH", "").strip()
    delta_rms_match = (
        (env_drms.lower() not in ("0", "false", "no", "off"))
        if env_drms
        else bool(raw.get("delta_rms_match", lc.get("delta_rms_match", False)))
    )
    env_t = os.environ.get("VLLM_LOOPED_NUM_PASSES", "").strip()
    num_passes = 1 if control_t1 else (int(env_t) if env_t else int(raw.get("num_passes", lc.get("num_passes", 3))))

    env_omega = os.environ.get("VLLM_LOOPED_CD_OMEGA", "").strip()
    if env_omega:
        cd_omega = float(env_omega)
    elif "loop_cd_omega" in raw:
        cd_omega = float(raw["loop_cd_omega"])
    elif "loop_cd_omega" in lc:
        cd_omega = float(lc["loop_cd_omega"])
    else:
        cd_omega = 0.15 if num_passes >= 3 else 0.0

    cd_ref = os.environ.get("VLLM_LOOPED_CD_REF", "").strip() or str(lc.get("loop_cd_ref", "first"))
    mixer_layers = tuple(int(x) for x in lc.get("mixer_layers", (19, 23, 27, 31)))

    return VllmLoopNextRuntimeConfig(
        ckpt_path=ckpt_path,
        num_passes=num_passes,
        max_trained_passes=int(lc.get("max_trained_passes", 4)),
        core_start=int(lc.get("core_start", 16)),
        core_end=int(lc.get("core_end", 32)),
        hc_count=int(getattr(text_cfg, "hc_count", lc.get("hc_count", 4))),
        hidden_size=int(getattr(text_cfg, "hidden_size", lc.get("hidden_size", 2560))),
        entry_rank=int(lc.get("entry_rank", 128)),
        mixer_rank=int(lc.get("mixer_rank", 128)),
        mixer_layers=mixer_layers,
        mixer_source=str(lc.get("mixer_source", "layer_tap")),
        s_hat_mode=str(lc.get("s_hat_mode", "rms_match")),
        lora_rank=int(lc.get("lora_rank", 16)),
        lora_alpha=float(lc.get("lora_alpha", 32.0)),
        coda_lora_rank=int(lc.get("coda_lora_rank", 16)),
        coda_lora_layers=int(lc.get("coda_lora_layers", 16)),
        gate_lora_rank=int(lc.get("gate_lora_rank", 0)),
        coda_gate_lora_rank=int(lc.get("coda_gate_lora_rank", 0)),
        per_pass_conditioning=bool(lc.get("per_pass_conditioning", True)),
        fp32_lora_eval=bool(lc.get("fp32_lora_eval", False)),
        loop_cd_omega=cd_omega,
        loop_cd_ref=cd_ref,
        loop_cd_rms_match=bool(lc.get("loop_cd_rms_match", True)),
        loop_cd_rms_mode=str(lc.get("loop_cd_rms_mode", "per_stream")),
        delta_rms_match=delta_rms_match,
        control_t1=control_t1,
        fused_mixers=env_flag("VLLM_LOOPED_FUSED_MIXERS", True),
        fused_entry=env_flag("VLLM_LOOPED_FUSED_ENTRY", True),
        stacked_lora=env_flag("VLLM_LOOPED_STACKED_LORA", True),
        merge_coda_lora=env_flag("VLLM_LOOPED_MERGE_CODA_LORA", True),
    )


def share_qwen4_decoder_layer_weights(dst_layer: nn.Module, src_layer: nn.Module) -> None:
    """Share every frozen weight-bearing submodule of `src_layer` into `dst_layer` by reference (`0 GB` extra VRAM),
    while keeping `dst_layer`'s V1 Hybrid cache objects (`Attention`, `QwenGatedDeltaNet`, `QSAIndexer`) distinct!
    """
    dst_layer.attn_hyper_connection = src_layer.attn_hyper_connection
    dst_layer.mlp_hyper_connection = src_layer.mlp_hyper_connection
    if hasattr(src_layer, "ple"):
        dst_layer.ple = src_layer.ple

    # Share routed FP8 experts (`2.51 GiB/layer`), router, and shared_expert_gate by reference;
    # keep `dst_layer.mlp.shared_expert` container distinct so pass-specific LoRAs attach cleanly!
    if hasattr(src_layer.mlp, "experts"):
        dst_exp = getattr(dst_layer.mlp, "experts", None)
        src_exp = src_layer.mlp.experts
        already_shared_routed = (
            dst_exp is not None
            and dst_exp is not src_exp
            and getattr(dst_exp, "routed_experts", None) is getattr(src_exp, "routed_experts", object())
        )
        if not already_shared_routed:
            dst_layer.mlp.experts = src_exp
    if hasattr(src_layer.mlp, "gate"):
        dst_layer.mlp.gate = src_layer.mlp.gate
        dst_exp = getattr(dst_layer.mlp, "experts", None)
        if dst_exp is not None and dst_exp is not getattr(src_layer.mlp, "experts", None) and hasattr(dst_exp, "gate"):
            dst_exp.gate = dst_layer.mlp.gate
    if hasattr(src_layer.mlp, "shared_expert_gate"):
        dst_layer.mlp.shared_expert_gate = src_layer.mlp.shared_expert_gate
        dst_exp = getattr(dst_layer.mlp, "experts", None)
        if (
            dst_exp is not None
            and dst_exp is not getattr(src_layer.mlp, "experts", None)
            and getattr(dst_exp, "shared_expert_gate", None) is not None
        ):
            dst_exp.shared_expert_gate = dst_layer.mlp.shared_expert_gate
    if hasattr(src_layer.mlp, "shared_expert") and hasattr(dst_layer.mlp, "shared_expert"):
        for attr in ("gate_up_proj", "gate_proj", "up_proj", "down_proj", "expert_gate"):
            if hasattr(src_layer.mlp.shared_expert, attr):
                setattr(dst_layer.mlp.shared_expert, attr, getattr(src_layer.mlp.shared_expert, attr))

    if getattr(src_layer, "layer_type", None) == "linear_attention" or hasattr(src_layer, "linear_attn"):
        dst_la, src_la = dst_layer.linear_attn, src_layer.linear_attn
        for attr in ("in_proj_qkvz", "in_proj_qkv", "in_proj_z", "in_proj_ba", "in_proj_a", "in_proj_b", "out_proj", "conv1d", "A_log", "dt_bias", "norm"):
            if hasattr(src_la, attr):
                setattr(dst_la, attr, getattr(src_la, attr))
    else:
        dst_sa, src_sa = dst_layer.self_attn, src_layer.self_attn
        for attr in ("qkv_proj", "q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm", "rotary_emb"):
            if hasattr(src_sa, attr):
                setattr(dst_sa, attr, getattr(src_sa, attr))
        if hasattr(src_sa, "indexer") and src_sa.indexer is not None and hasattr(dst_sa, "indexer") and dst_sa.indexer is not None:
            for iattr in ("index_qk_proj", "q_layernorm", "k_layernorm", "rotary_emb"):
                if hasattr(src_sa.indexer, iattr):
                    setattr(dst_sa.indexer, iattr, getattr(src_sa.indexer, iattr))


def attach_or_update_qwen4_layer_loras(
    layer: nn.Module,
    tensors: Dict[str, torch.Tensor],
    *,
    layer_idx: int,
    rcfg: VllmLoopNextRuntimeConfig,
    p_idx: Optional[int],
    rem_idx: Optional[int],
    tp_rank: int,
    tp_size: int,
    dtype: torch.dtype,
    device: torch.device,
    text_cfg,
    merge_into_base: bool = False,
) -> int:
    """Attach or in-place update pre-folded `SlicedLoRALinear`s on either fused vLLM or split projections.

    With `merge_into_base=True` (only for layers whose weights no other pass shares, i.e. the coda), the
    deltas are added into unquantized base weights instead; quantized projections still get a wrapper.
    """
    attached = 0
    pfx = f"layers.{layer_idx}"
    is_row_tp = tp_size > 1

    def _fold(subkey: str, shard_mode: str):
        pair = fold_lora_pair_tp(
            tensors,
            f"{pfx}.{subkey}",
            lora_alpha=rcfg.lora_alpha,
            p_idx=p_idx,
            rem_idx=rem_idx,
            per_pass=rcfg.per_pass_conditioning and p_idx is not None,
            max_trained_slot=rcfg.max_trained_slot,
            tp_rank=tp_rank,
            tp_size=tp_size,
            shard_mode=shard_mode,
            dtype=dtype,
        )
        return (pair[0].to(device), pair[1].to(device)) if pair is not None else None

    def _install(parent: nn.Module, attr: str, slices, row_allreduce: bool = False):
        nonlocal attached
        if not slices:
            return
        cur = getattr(parent, attr)
        if isinstance(cur, SlicedLoRALinear):
            cur.update_slices_(slices)
        elif merge_into_base and merge_lora_slices_into_linear_(cur, slices):
            pass
        else:
            setattr(
                parent,
                attr,
                SlicedLoRALinear(
                    cur,
                    slices,
                    fp32_eval=rcfg.fp32_lora_eval,
                    all_reduce_rank_hidden=row_allreduce,
                    stacked=rcfg.stacked_lora,
                ),
            )
        attached += len(slices)

    # 1. Attention / GDN projections (supports both vLLM fused `in_proj_qkvz`/`qkv_proj` and split linears!)
    if hasattr(layer, "linear_attn"):
        la = layer.linear_attn
        key_dim = (text_cfg.linear_num_key_heads * text_cfg.linear_key_head_dim) // tp_size
        val_dim = (text_cfg.linear_num_value_heads * text_cfg.linear_value_head_dim) // tp_size
        qkv_local = 2 * key_dim + val_dim
        nv_local = text_cfg.linear_num_value_heads // tp_size

        p_qkv = _fold("linear_attn.in_proj_qkv", "col")
        p_z = _fold("linear_attn.in_proj_z", "col")
        if hasattr(la, "in_proj_qkvz"):
            sl = []
            if p_qkv is not None:
                sl.append((0, qkv_local, p_qkv[0], p_qkv[1]))
            if p_z is not None:
                sl.append((qkv_local, qkv_local + val_dim, p_z[0], p_z[1]))
            _install(la, "in_proj_qkvz", sl)
        else:
            if p_qkv is not None:
                _install(la, "in_proj_qkv", [(0, qkv_local, p_qkv[0], p_qkv[1])])
            if p_z is not None:
                _install(la, "in_proj_z", [(0, val_dim, p_z[0], p_z[1])])

        p_b = _fold("linear_attn.in_proj_b", "col")
        p_a = _fold("linear_attn.in_proj_a", "col")
        if hasattr(la, "in_proj_ba"):
            sl_ba = []
            if p_b is not None:
                sl_ba.append((0, nv_local, p_b[0], p_b[1]))
            if p_a is not None:
                sl_ba.append((nv_local, 2 * nv_local, p_a[0], p_a[1]))
            _install(la, "in_proj_ba", sl_ba)
        else:
            if p_b is not None:
                _install(la, "in_proj_b", [(0, nv_local, p_b[0], p_b[1])])
            if p_a is not None:
                _install(la, "linear_attn.in_proj_a" if False else "in_proj_a", [(0, nv_local, p_a[0], p_a[1])])

        p_out = _fold("linear_attn.out_proj", "row")
        if p_out is not None:
            _install(la, "out_proj", [(0, rcfg.hidden_size, p_out[0], p_out[1])], row_allreduce=is_row_tp)
    else:
        sa = layer.self_attn
        q_local = (text_cfg.num_attention_heads * text_cfg.head_dim * 2) // tp_size
        kv_local = (max(1, text_cfg.num_key_value_heads // tp_size)) * text_cfg.head_dim

        pq = _fold("self_attn.q_proj", "col")
        pk = _fold("self_attn.k_proj", "col")
        pv = _fold("self_attn.v_proj", "col")
        if hasattr(sa, "qkv_proj"):
            sl_qkv = []
            if pq is not None:
                sl_qkv.append((0, q_local, pq[0], pq[1]))
            if pk is not None:
                sl_qkv.append((q_local, q_local + kv_local, pk[0], pk[1]))
            if pv is not None:
                sl_qkv.append((q_local + kv_local, q_local + 2 * kv_local, pv[0], pv[1]))
            _install(sa, "qkv_proj", sl_qkv)
        else:
            if pq is not None:
                _install(sa, "q_proj", [(0, q_local, pq[0], pq[1])])
            if pk is not None:
                _install(sa, "k_proj", [(0, kv_local, pk[0], pk[1])])
            if pv is not None:
                _install(sa, "v_proj", [(0, kv_local, pv[0], pv[1])])

        po = _fold("self_attn.o_proj", "row")
        if po is not None:
            _install(sa, "o_proj", [(0, rcfg.hidden_size, po[0], po[1])], row_allreduce=is_row_tp)

        if hasattr(sa, "indexer"):
            pi = _fold("self_attn.indexer.index_qk_proj", "none")
            if pi is not None:
                idx_out = (text_cfg.indexer_n_heads + text_cfg.indexer_kv_heads) * text_cfg.indexer_head_dim
                _install(sa.indexer, "index_qk_proj", [(0, idx_out, pi[0], pi[1])])

    # 2. Shared Expert MLP (`gate_up_proj` fused in vLLM OR split `gate_proj`, `up_proj`)
    sh = layer.mlp.shared_expert
    sh_inter_local = text_cfg.shared_expert_intermediate_size // tp_size
    pg = _fold("mlp.shared_expert.gate_proj", "col")
    pu = _fold("mlp.shared_expert.up_proj", "col")
    pd = _fold("mlp.shared_expert.down_proj", "row")
    if hasattr(sh, "gate_up_proj"):
        sl_gu = []
        if pg is not None:
            sl_gu.append((0, sh_inter_local, pg[0], pg[1]))
        if pu is not None:
            sl_gu.append((sh_inter_local, 2 * sh_inter_local, pu[0], pu[1]))
        _install(sh, "gate_up_proj", sl_gu)
    else:
        if pg is not None:
            _install(sh, "gate_proj", [(0, sh_inter_local, pg[0], pg[1])])
        if pu is not None:
            _install(sh, "up_proj", [(0, sh_inter_local, pu[0], pu[1])])
    if pd is not None:
        _install(sh, "down_proj", [(0, rcfg.hidden_size, pd[0], pd[1])], row_allreduce=is_row_tp)

    # 3. MoE Router LoRA (`mlp.gate.lora_proj` in v1 or `mlp.gate` in v3; replicated across TP)
    pr = _fold("mlp.gate.lora_proj", "none")
    if pr is None:
        pr = _fold("mlp.gate", "none")
    if pr is not None and hasattr(layer.mlp, "gate"):
        n_exp = int(text_cfg.num_experts)
        r_slices = [(0, n_exp, pr[0], pr[1])]
        cur_gate = layer.mlp.gate
        if isinstance(cur_gate, SlicedTopKRouter):
            cur_gate.lora_linear.update_slices_(r_slices)
            attached += 1
        elif merge_into_base and merge_lora_slices_into_linear_(cur_gate, r_slices):
            # Router weight now carries the LoRA: the fused shared-expert gate can stay on. Drop any cached
            # `cat([gate.weight, shared_expert_gate.weight])` so it is rebuilt from the merged weight.
            exp = getattr(layer.mlp, "experts", None)
            if exp is not None and getattr(exp, "_combined_gate_weight", None) is not None:
                exp._combined_gate_weight = None
            attached += 1
        elif hasattr(cur_gate, "top_k") and hasattr(cur_gate, "norm_topk_prob"):
            lin = nn.Linear(
                int(cur_gate.hidden_dim),
                int(cur_gate.num_experts),
                bias=False,
                device=cur_gate.weight.device,
                dtype=cur_gate.weight.dtype,
            )
            lin.weight = cur_gate.weight
            layer.mlp.gate = SlicedTopKRouter(
                cur_gate,
                SlicedLoRALinear(lin, r_slices, fp32_eval=rcfg.fp32_lora_eval, stacked=rcfg.stacked_lora),
            )
            attached += 1
        else:
            _install(layer.mlp, "gate", r_slices)
            exp = getattr(layer.mlp, "experts", None)
            if exp is not None and hasattr(exp, "gate"):
                exp.gate = layer.mlp.gate
                if hasattr(exp, "_fse_fuse_gate"):
                    exp._fse_fuse_gate = False
                if hasattr(exp, "_combined_gate_weight"):
                    exp._combined_gate_weight = None

    return attached


class LoopedQwen4ExpController(nn.Module):
    """Portable recurrent controller wrapping any vLLM or PyTorch `qwen4_exp` backbone's decoder layers.

    Works identically with:
      * Upstream `vllm.model_executor.models.qwen4_exp` (on H200 / 3090 Docker)
      * Standalone PyTorch `Qwen4ExpTextModel` (for CPU/3090 parity tests without requiring full vLLM runtime)
    """

    def __init__(
        self,
        *,
        base_layers: nn.ModuleList,
        extra_pass_layers: List[nn.ModuleList],  # len = max_passes - 1, each len = (core_end - core_start)
        final_mixer: nn.Module,
        rcfg: VllmLoopNextRuntimeConfig,
        text_cfg,
        tp_rank: int = 0,
        tp_size: int = 1,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device = torch.device("cpu"),
        defer_ckpt_load: bool = False,
    ) -> None:
        super().__init__()
        self.base_layers = base_layers
        self.extra_pass_layers = nn.ModuleList(extra_pass_layers)
        self.final_mixer = final_mixer
        self.rcfg = rcfg
        self.text_cfg = text_cfg
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.dtype = dtype
        self.device = device

        n_extra = len(self.extra_pass_layers)
        self.entries = nn.ModuleList(
            [
                PreFoldedFourStreamEntry(
                    rcfg.hc_count,
                    rcfg.hidden_size,
                    rcfg.entry_rank,
                    s_hat_mode=rcfg.s_hat_mode,
                ).to(device)
                for _ in range(n_extra)
            ]
        )
        self.mixers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        str(lid): PreFoldedGroupedCrossPassMixer(rcfg.hc_count, rcfg.hidden_size, rcfg.mixer_rank).to(device)
                        for lid in rcfg.mixer_layers
                    }
                )
                for _ in range(n_extra)
            ]
        )

        # Fold the workspace entry's `norm_a` weight and mix gate into its low-rank factors
        # (`VLLM_LOOPED_FUSED_ENTRY=0` disables).
        if rcfg.fused_entry:
            for entry in self.entries:
                entry.enable_folding_()

        # Fold each mixer's norm weight / gate into its low-rank factors and, when every mixer of a pass
        # reads the same core-exit state, batch them into one GEMM (`VLLM_LOOPED_FUSED_MIXERS=0` disables).
        self.mixer_groups: Optional[nn.ModuleList] = None
        if rcfg.fused_mixers and rcfg.mixer_layers:
            if rcfg.mixer_source == "core_exit":
                self.mixer_groups = nn.ModuleList(
                    [
                        FusedCrossPassMixerGroup(
                            rcfg.mixer_layers, [self.mixers[p_idx][str(lid)] for lid in rcfg.mixer_layers]
                        )
                        for p_idx in range(n_extra)
                    ]
                )
            else:
                for p_idx in range(n_extra):
                    for lid in rcfg.mixer_layers:
                        self.mixers[p_idx][str(lid)].enable_folding_()

        for p_idx, pass_layers in enumerate(self.extra_pass_layers):
            for offset, dst_layer in enumerate(pass_layers):
                src_layer = self.base_layers[rcfg.core_start + offset]
                share_qwen4_decoder_layer_weights(dst_layer, src_layer)

        if rcfg.ckpt_path and not defer_ckpt_load:
            self.reload_loop_adapter_inplace(rcfg.ckpt_path, num_passes=rcfg.num_passes, cd_omega=rcfg.loop_cd_omega)

    @torch.no_grad()
    def reload_loop_adapter_inplace(
        self,
        ckpt_or_tensors: str | Path | Dict[str, torch.Tensor],
        *,
        num_passes: Optional[int] = None,
        cd_omega: Optional[float] = None,
    ) -> int:
        """Hot-swap or RLVR-sync `168 MB` loop adapter in `<5 ms` via fixed-address `.copy_()`."""
        if getattr(self, "_coda_merged", False):
            raise RuntimeError(
                "The coda LoRAs were merged into the base weights at load time (VLLM_LOOPED_MERGE_CODA_LORA=1), "
                "so the loop adapter cannot be reloaded in place. Restart with VLLM_LOOPED_MERGE_CODA_LORA=0 "
                "to use reload_loop_adapter_inplace()."
            )
        if num_passes is not None:
            self.rcfg.num_passes = int(num_passes)
        if cd_omega is not None:
            self.rcfg.loop_cd_omega = float(cd_omega)

        if isinstance(ckpt_or_tensors, (str, Path)):
            resolved_p, meta_p = resolve_vllm_ckpt_spec(str(ckpt_or_tensors))
            if meta_p and meta_p.is_file():
                meta_d = json.loads(meta_p.read_text(encoding="utf-8"))
                lc_d = meta_d.get("loop_config", meta_d)
                env_drms = os.environ.get("VLLM_LOOPED_DELTA_RMS_MATCH", "").strip()
                if not env_drms:
                    self.rcfg.delta_rms_match = bool(lc_d.get("delta_rms_match", False))
            raw_tensors = st_torch.load_file(str(resolved_p or ckpt_or_tensors), device="cpu")
        else:
            raw_tensors = ckpt_or_tensors
        tensors = _normalize_vllm_ckpt_tensors(raw_tensors, self.rcfg)
        T = 1 if self.rcfg.control_t1 else self.rcfg.num_passes
        total_attached = 0

        if self.rcfg.control_t1:
            # Single-pass LoRA control (48 layers total): attach Core LoRAs (p_idx=0, rem_idx=0)
            # directly onto base_layers[core_start..core_end-1] with zero inter-pass state mixing!
            for lid in range(self.rcfg.core_start, self.rcfg.core_end):
                total_attached += attach_or_update_qwen4_layer_loras(
                    self.base_layers[lid],
                    tensors,
                    layer_idx=lid,
                    rcfg=self.rcfg,
                    p_idx=0,
                    rem_idx=0,
                    tp_rank=self.tp_rank,
                    tp_size=self.tp_size,
                    dtype=self.dtype,
                    device=self.device,
                    text_cfg=self.text_cfg,
                )
        else:
            for p in range(1, min(T, len(self.extra_pass_layers) + 1)):
                p_idx = p - 1
                rem_idx = T - 1 - p
                self.entries[p_idx].load_from_ckpt(
                    tensors,
                    p_idx=p_idx,
                    rem_idx=rem_idx,
                    per_pass=self.rcfg.per_pass_conditioning,
                    max_trained_slot=self.rcfg.max_trained_slot,
                    delta_rms_match=self.rcfg.delta_rms_match,
                )
                for lid in self.rcfg.mixer_layers:
                    self.mixers[p_idx][str(lid)].load_from_ckpt(
                        tensors,
                        layer_idx=lid,
                        p_idx=p_idx,
                        rem_idx=rem_idx,
                        per_pass=self.rcfg.per_pass_conditioning,
                        max_trained_slot=self.rcfg.max_trained_slot,
                        delta_rms_match=self.rcfg.delta_rms_match,
                    )
                for offset, layer in enumerate(self.extra_pass_layers[p_idx]):
                    lid = self.rcfg.core_start + offset
                    total_attached += attach_or_update_qwen4_layer_loras(
                        layer,
                        tensors,
                        layer_idx=lid,
                        rcfg=self.rcfg,
                        p_idx=p_idx,
                        rem_idx=rem_idx,
                        tp_rank=self.tp_rank,
                        tp_size=self.tp_size,
                        dtype=self.dtype,
                        device=self.device,
                        text_cfg=self.text_cfg,
                    )

        coda_end = min(len(self.base_layers), self.rcfg.core_end + self.rcfg.coda_lora_layers)
        if (T > 1 or self.rcfg.control_t1) and (self.rcfg.coda_lora_rank > 0 or self.rcfg.coda_gate_lora_rank > 0):
            merge = bool(self.rcfg.merge_coda_lora)
            for lid in range(self.rcfg.core_end, coda_end):
                total_attached += attach_or_update_qwen4_layer_loras(
                    self.base_layers[lid],
                    tensors,
                    layer_idx=lid,
                    rcfg=self.rcfg,
                    p_idx=None,
                    rem_idx=None,
                    tp_rank=self.tp_rank,
                    tp_size=self.tp_size,
                    dtype=self.dtype,
                    device=self.device,
                    text_cfg=self.text_cfg,
                    merge_into_base=merge,
                )
            self._coda_merged = merge and coda_end > self.rcfg.core_end

        return total_attached

    def pass_mixer_hidden(self, p_idx: int, s_prev: torch.Tensor):
        """Return `(group, hidden)` for the batched mixers of extra pass `p_idx`, or `(None, None)`."""
        if self.mixer_groups is None or self.rcfg.mixer_source != "core_exit":
            return None, None
        group = self.mixer_groups[p_idx]
        return group, group.hidden(s_prev)

    def run_recurrent_trunk(
        self,
        stream_h: torch.Tensor,  # [N, 4 * D] or [B, S, 4 * D] post-embed repeat
        layer_runner,  # Callable[(layer: nn.Module, stream_h: torch.Tensor, layer_idx: int) -> torch.Tensor]
        *,
        apply_loop_cd: bool = True,
    ) -> torch.Tensor:
        T = self.rcfg.num_passes
        n_layers = len(self.base_layers)
        mixer_set = set(self.rcfg.mixer_layers)
        is_core_exit = self.rcfg.mixer_source == "core_exit"

        # Prelude `0 .. core_start - 1`
        for lid in range(self.rcfg.core_start):
            stream_h = layer_runner(self.base_layers[lid], stream_h, lid)

        anchor_h = stream_h
        prev_taps: Dict[int, torch.Tensor] = {}

        # Core Pass 0 (`core_start .. core_end - 1`, unmodified base layers!)
        for lid in range(self.rcfg.core_start, self.rcfg.core_end):
            if not is_core_exit and T > 1 and lid in mixer_set:
                prev_taps[lid] = stream_h
            stream_h = layer_runner(self.base_layers[lid], stream_h, lid)

        if T == 1:
            for lid in range(self.rcfg.core_end, n_layers):
                stream_h = layer_runner(self.base_layers[lid], stream_h, lid)
            return self.final_mixer(stream_h)

        s_0 = stream_h
        s_prev = s_0
        s_penultimate = s_0

        # Extra Core Passes `p = 1 .. T - 1`
        for p in range(1, T):
            p_idx = p - 1
            if p == T - 1:
                s_penultimate = s_prev
            h_cur = self.entries[p_idx](anchor_h, s_prev)
            next_taps: Dict[int, torch.Tensor] = {}
            pass_layers = self.extra_pass_layers[p_idx]
            mix_group, mix_h = self.pass_mixer_hidden(p_idx, s_prev)

            for offset in range(self.rcfg.core_end - self.rcfg.core_start):
                lid = self.rcfg.core_start + offset
                if lid in mixer_set:
                    if mix_group is not None:
                        h_cur = self.mixers[p_idx][str(lid)].forward_from_hidden(
                            h_cur, mix_group.hidden_slice(mix_h, lid)
                        )
                    else:
                        m_in = s_prev if is_core_exit else prev_taps[lid]
                        if not is_core_exit and p < T - 1:
                            next_taps[lid] = h_cur
                        h_cur = self.mixers[p_idx][str(lid)](h_cur, m_in)
                h_cur = layer_runner(pass_layers[offset], h_cur, lid)

            prev_taps = next_taps
            s_prev = h_cur

        coda_in = s_prev
        omega = self.rcfg.loop_cd_omega
        if apply_loop_cd and omega != 0.0 and T >= 2:
            ref_s = s_0 if self.rcfg.loop_cd_ref == "first" else s_penultimate
            orig_dt = coda_in.dtype
            if self.rcfg.loop_cd_rms_mode == "global":
                mf_flat = coda_in.float()
                rf_flat = ref_s.float()
                ext_flat = mf_flat + float(omega) * (mf_flat - rf_flat)
                if self.rcfg.loop_cd_rms_match:
                    ext_flat = rms_match_fp32(ext_flat, mf_flat)
                coda_in = ext_flat.to(orig_dt)
            else:
                mf = coda_in.reshape(*coda_in.shape[:-1], self.rcfg.hc_count, self.rcfg.hidden_size).float()
                rf = ref_s.reshape(*ref_s.shape[:-1], self.rcfg.hc_count, self.rcfg.hidden_size).float()
                ext = mf + float(omega) * (mf - rf)
                if self.rcfg.loop_cd_rms_match:
                    ext = rms_match_fp32(ext, mf)
                coda_in = ext.flatten(-2).to(orig_dt)

        # Coda `core_end .. n_layers - 1`
        stream_h = coda_in
        for lid in range(self.rcfg.core_end, n_layers):
            stream_h = layer_runner(self.base_layers[lid], stream_h, lid)
        return self.final_mixer(stream_h)


def _import_vllm_qwen4_exp_module():
    """Import real `vLLM 0.34+` `vllm.models.qwen4_exp.{nvidia,amd}.model` or fallback `vllm.model_executor.models.qwen4_exp`."""
    try:
        from vllm.platforms import current_platform

        if current_platform.is_rocm():
            from vllm.models.qwen4_exp.amd import model as vllm_q4  # type: ignore
        else:
            from vllm.models.qwen4_exp.nvidia import model as vllm_q4  # type: ignore
        return vllm_q4
    except Exception:
        from vllm.model_executor.models import qwen4_exp as vllm_q4  # type: ignore

        return vllm_q4


# Lazy vLLM model subclass factory so importing `vllm_looped_qwen4_exp` in unit tests works even on macOS without vLLM!
def _define_vllm_classes():
    try:
        from vllm.config import VllmConfig
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
        from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper

        vllm_q4 = _import_vllm_qwen4_exp_module()
    except Exception:
        return None, None

    BaseCausalLM = getattr(vllm_q4, "Qwen4ExpForCausalLM", None) or getattr(vllm_q4, "Qwen4ExpForCausalLMBase", None)
    BaseCondGen = getattr(vllm_q4, "Qwen4ExpForConditionalGeneration", None)
    DecoderLayerCls = getattr(vllm_q4, "Qwen4ExpDecoderLayer", None) or getattr(vllm_q4, "Qwen4ExpTextDecoderLayer", None)
    ignored_missing_suffixes = getattr(vllm_q4, "_QWEN4_EXP_IGNORED_MISSING_SUFFIXES", None)
    if BaseCausalLM is None or DecoderLayerCls is None:
        return None, None

    def _attach_controller_to_trunk(owner: nn.Module, trunk: nn.Module, vllm_config: VllmConfig, prefix: str) -> None:
        rcfg = resolve_vllm_loop_config(vllm_config.model_config.hf_config)
        text_cfg = vllm_config.model_config.hf_text_config
        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()

        layer_sig = inspect.signature(DecoderLayerCls.__init__)
        try:
            from vllm.model_executor.models import qwen3_next as _qwen3_next_mod
        except Exception:
            _qwen3_next_mod = None

        n_extra = max(1, rcfg.num_passes - 1) if rcfg.num_passes > 1 else 0
        extra_lists: List[nn.ModuleList] = []
        for p in range(1, n_extra + 1):
            pass_tag = chr(ord("a") + p)
            pass_layers = nn.ModuleList()
            for lid in range(rcfg.core_start, rcfg.core_end):
                extra_prefix = f"{prefix}.loop_pass_{pass_tag}.layers.{lid}"
                lkw: Dict[str, Any] = {"prefix": extra_prefix}
                if "vllm_config" in layer_sig.parameters:
                    lkw["vllm_config"] = vllm_config
                if "config" in layer_sig.parameters:
                    lkw["config"] = getattr(trunk, "config", text_cfg)
                if "layer_idx" in layer_sig.parameters:
                    lkw["layer_idx"] = lid
                if "layer_type" in layer_sig.parameters:
                    lkw["layer_type"] = text_cfg.layer_types[lid]
                if "topk_indices_buffer" in layer_sig.parameters:
                    lkw["topk_indices_buffer"] = getattr(trunk, "topk_indices_buffer", None)

                src_experts = getattr(getattr(trunk.layers[lid], "mlp", None), "experts", None)
                reuse_runner = (
                    _qwen3_next_mod is not None
                    and hasattr(_qwen3_next_mod, "FusedMoEFactory")
                    and src_experts is not None
                    and hasattr(src_experts, "routed_experts")
                    and hasattr(src_experts, "router")
                    and hasattr(src_experts, "moe_config")
                )
                if reuse_runner:
                    orig_factory = _qwen3_next_mod.FusedMoEFactory

                    def _shared_moe_factory(*_a, _se=src_experts, **f_kw):
                        return type(_se)(
                            layer_name=f_kw["prefix"],
                            moe_config=_se.moe_config,
                            router=_se.router,
                            routed_experts=_se.routed_experts,
                            enable_dbo=_se.enable_dbo,
                            gate=f_kw.get("gate"),
                            shared_experts=f_kw.get("shared_experts"),
                            shared_expert_gate=f_kw.get("shared_expert_gate"),
                            routed_input_transform=_se.routed_input_transform,
                            routed_output_transform=_se.routed_output_transform,
                            routed_scaling_factor=_se.routed_scaling_factor,
                        )

                    _qwen3_next_mod.FusedMoEFactory = _shared_moe_factory
                    try:
                        dst_layer = DecoderLayerCls(**lkw)
                    finally:
                        _qwen3_next_mod.FusedMoEFactory = orig_factory
                else:
                    dst_layer = DecoderLayerCls(**lkw)

                # Share 2.51 GiB 512-expert buffers immediately one layer at a time so 1x H200 never spikes +40 GiB!
                share_qwen4_decoder_layer_weights(dst_layer, trunk.layers[lid])
                pass_layers.append(dst_layer)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            extra_lists.append(pass_layers)

        dev = next(trunk.parameters()).device
        dt = vllm_config.model_config.dtype
        # Defer ckpt attachment until AFTER load_weights() so base parameter qualnames stay intact during loading!
        ctrl = LoopedQwen4ExpController(
            base_layers=trunk.layers,
            extra_pass_layers=extra_lists,
            final_mixer=trunk.hyper_connection_mixer,
            rcfg=rcfg,
            text_cfg=text_cfg,
            tp_rank=tp_rank,
            tp_size=tp_size,
            dtype=dt,
            device=dev,
            defer_ckpt_load=True,
        )
        owner.loop_controller = ctrl
        owner._loop_weights_bound = False

        orig_trunk_forward = trunk.forward
        layer_fwd_params = set(inspect.signature(trunk.layers[0].forward).parameters)
        uses_deferred_hc = "prev_block_output" in layer_fwd_params and "prev_injection" in layer_fwd_params
        has_ple_prefetch = hasattr(trunk, "_start_layer_ple_prefetch")

        def _call_layer_deferred(layer_mod: nn.Module, h: torch.Tensor, bo, inj, positions: torch.Tensor, ple_toks, qsl, ng_ctx):
            if uses_deferred_hc:
                return layer_mod(
                    hidden_states=h,
                    prev_block_output=bo,
                    prev_injection=inj,
                    positions=positions,
                    input_ids=ple_toks,
                    query_start_loc=qsl,
                    ngram_context=ng_ctx,
                )
            kw: Dict[str, Any] = {"positions": positions, "hidden_states": h}
            if "ple_input_ids" in layer_fwd_params:
                kw["ple_input_ids"] = ple_toks
            elif "input_ids" in layer_fwd_params:
                kw["input_ids"] = ple_toks
            out = layer_mod(**kw)
            if isinstance(out, tuple):
                if len(out) == 2 and out[1] is not None and isinstance(out[1], torch.Tensor):
                    return out[0] + out[1], None, None
                return out[0], None, None
            return out, None, None

        def _mat_hc(layer_mod: nn.Module, h: torch.Tensor, bo, inj) -> torch.Tensor:
            if bo is None:
                return h
            return layer_mod.mlp_hyper_connection.combine(h, bo, inj)

        def patched_trunk_forward(
            input_ids: Optional[torch.Tensor],
            positions: torch.Tensor,
            intermediate_tensors=None,
            inputs_embeds: Optional[torch.Tensor] = None,
            ple_input_ids: Optional[torch.Tensor] = None,
            query_start_loc: Optional[torch.Tensor] = None,
            ngram_context: Optional[torch.Tensor] = None,
            **kwargs,
        ):
            T = ctrl.rcfg.num_passes
            if T <= 1:
                sup_params = inspect.signature(orig_trunk_forward).parameters
                fkw: Dict[str, Any] = {}
                if ple_input_ids is not None and "ple_input_ids" in sup_params:
                    fkw["ple_input_ids"] = ple_input_ids
                if "query_start_loc" in sup_params:
                    fkw["query_start_loc"] = query_start_loc
                if "ngram_context" in sup_params:
                    fkw["ngram_context"] = ngram_context
                for k, v in kwargs.items():
                    if k in sup_params:
                        fkw[k] = v
                return orig_trunk_forward(input_ids, positions, intermediate_tensors, inputs_embeds, **fkw)

            ple_toks = ple_input_ids if ple_input_ids is not None else input_ids
            if ple_toks is None and inputs_embeds is not None and hasattr(trunk, "reverse_embedding"):
                ple_toks = trunk.reverse_embedding(inputs_embeds)

            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            elif hasattr(trunk, "embed_input_ids"):
                hidden_states = trunk.embed_input_ids(input_ids)
            else:
                hidden_states = trunk.embed_tokens(input_ids)

            if hidden_states.shape[-1] == ctrl.rcfg.hidden_size:
                hidden_states = hidden_states.repeat(*([1] * (hidden_states.ndim - 1)), ctrl.rcfg.hc_count)

            cs, ce = ctrl.rcfg.core_start, ctrl.rcfg.core_end
            mixer_set = set(ctrl.rcfg.mixer_layers)
            is_core_exit = ctrl.rcfg.mixer_source == "core_exit"

            # 1. Prelude (`0 .. core_start - 1`) with PLE prefetch & deferred HC
            bo = None
            inj = None
            if has_ple_prefetch and cs > 0:
                trunk._start_layer_ple_prefetch(ctrl.base_layers[0], ple_toks, query_start_loc, ngram_context)
            for lid in range(cs):
                if has_ple_prefetch and lid + 1 < cs:
                    trunk._start_layer_ple_prefetch(ctrl.base_layers[lid + 1], ple_toks, query_start_loc, ngram_context)
                hidden_states, bo, inj = _call_layer_deferred(
                    ctrl.base_layers[lid], hidden_states, bo, inj, positions, ple_toks, query_start_loc, ngram_context
                )
            if cs > 0:
                hidden_states = _mat_hc(ctrl.base_layers[cs - 1], hidden_states, bo, inj)
            anchor_h = hidden_states

            # 2. Core Pass 0 (`core_start .. core_end - 1`)
            prev_taps: Dict[int, torch.Tensor] = {}
            bo = None
            inj = None
            for lid in range(cs, ce):
                if not is_core_exit and lid in mixer_set:
                    hidden_states = _mat_hc(ctrl.base_layers[lid - 1], hidden_states, bo, inj) if bo is not None else hidden_states
                    bo, inj = None, None
                    prev_taps[lid] = hidden_states
                hidden_states, bo, inj = _call_layer_deferred(
                    ctrl.base_layers[lid], hidden_states, bo, inj, positions, None, None, None
                )
            if ce > cs:
                hidden_states = _mat_hc(ctrl.base_layers[ce - 1], hidden_states, bo, inj)

            s_0 = hidden_states
            s_prev = s_0
            s_penultimate = s_0

            # 3. Extra Core Passes (`p = 1 .. T - 1`)
            for p in range(1, T):
                p_idx = p - 1
                if p == T - 1:
                    s_penultimate = s_prev
                h_cur = ctrl.entries[p_idx](anchor_h, s_prev)
                next_taps: Dict[int, torch.Tensor] = {}
                pass_layers = ctrl.extra_pass_layers[p_idx]
                mix_group, mix_h = ctrl.pass_mixer_hidden(p_idx, s_prev)
                for offset in range(ce - cs):
                    lid = cs + offset
                    if lid in mixer_set:
                        if mix_group is not None:
                            h_cur = ctrl.mixers[p_idx][str(lid)].forward_from_hidden(
                                h_cur, mix_group.hidden_slice(mix_h, lid)
                            )
                        else:
                            m_in = s_prev if is_core_exit else prev_taps[lid]
                            if not is_core_exit and p < T - 1:
                                next_taps[lid] = h_cur
                            h_cur = ctrl.mixers[p_idx][str(lid)](h_cur, m_in)
                    h_cur, bo_p, inj_p = _call_layer_deferred(
                        pass_layers[offset], h_cur, None, None, positions, None, None, None
                    )
                    h_cur = _mat_hc(pass_layers[offset], h_cur, bo_p, inj_p)
                prev_taps = next_taps
                s_prev = h_cur

            # 4. Optional `LoopCD-Hidden`
            coda_in = s_prev
            omega = ctrl.rcfg.loop_cd_omega
            if omega != 0.0 and T >= 2:
                ref_s = s_0 if ctrl.rcfg.loop_cd_ref == "first" else s_penultimate
                orig_dt = coda_in.dtype
                if ctrl.rcfg.loop_cd_rms_mode == "global":
                    mf_flat, rf_flat = coda_in.float(), ref_s.float()
                    ext_flat = mf_flat + float(omega) * (mf_flat - rf_flat)
                    if ctrl.rcfg.loop_cd_rms_match:
                        ext_flat = rms_match_fp32(ext_flat, mf_flat)
                    coda_in = ext_flat.to(orig_dt)
                else:
                    mf = coda_in.reshape(*coda_in.shape[:-1], ctrl.rcfg.hc_count, ctrl.rcfg.hidden_size).float()
                    rf = ref_s.reshape(*ref_s.shape[:-1], ctrl.rcfg.hc_count, ctrl.rcfg.hidden_size).float()
                    ext = mf + float(omega) * (mf - rf)
                    if ctrl.rcfg.loop_cd_rms_match:
                        ext = rms_match_fp32(ext, mf)
                    coda_in = ext.flatten(-2).to(orig_dt)

            # 5. Coda (`core_end .. n_layers - 1`) + final mixer
            hidden_states = coda_in
            bo = None
            inj = None
            for lid in range(ce, len(ctrl.base_layers)):
                hidden_states, bo, inj = _call_layer_deferred(
                    ctrl.base_layers[lid], hidden_states, bo, inj, positions, None, None, None
                )
            if uses_deferred_hc and hasattr(ctrl.final_mixer, "combine_and_mix"):
                if bo is not None:
                    multi_h, sample_h, _ = ctrl.final_mixer.combine_and_mix(hidden_states, bo, inj)
                else:
                    multi_h, sample_h, _ = ctrl.final_mixer.mix(hidden_states)
                # Feed the MTP drafter the pre-final-mixer multi-stream state, exactly as stock
                # Qwen4ExpModel.forward does. Without this the drafter reads an uninitialised
                # buffer and speculative acceptance collapses to ~1.0 tokens/step.
                mtp_buf = getattr(trunk, "_mtp_hidden_buffer", None)
                if mtp_buf is not None:
                    mtp_buf[: multi_h.shape[0]].copy_(multi_h)
                return sample_h
            return ctrl.final_mixer(hidden_states)

        trunk.forward = patched_trunk_forward

    def _finalize_loop_weights(owner: nn.Module, loaded: set[str]) -> set[str]:
        ctrl: LoopedQwen4ExpController = owner.loop_controller
        for p_idx, pass_layers in enumerate(ctrl.extra_pass_layers):
            for offset, dst_layer in enumerate(pass_layers):
                src_layer = ctrl.base_layers[ctrl.rcfg.core_start + offset]
                share_qwen4_decoder_layer_weights(dst_layer, src_layer)
        n_attached = 0
        if ctrl.rcfg.ckpt_path and not getattr(owner, "_loop_weights_bound", False):
            n_attached = ctrl.reload_loop_adapter_inplace(
                ctrl.rcfg.ckpt_path,
                num_passes=ctrl.rcfg.num_passes,
                cd_omega=ctrl.rcfg.loop_cd_omega,
            )
            owner._loop_weights_bound = True
        for name, _ in owner.named_parameters():
            if name not in loaded:
                cand = (
                    name.replace(".base_router.", ".")
                    .replace(".lora_linear.base.", ".")
                    .replace(".base.", ".")
                )
                if cand in loaded or name.startswith("loop_controller.") or ".loop_controller." in name:
                    loaded.add(name)
        print(
            f"[vllm_looped_qwen4_exp: bound weights on tp_rank={ctrl.tp_rank}/{ctrl.tp_size} "
            f"device={ctrl.device} (T={ctrl.rcfg.num_passes} cd_omega={ctrl.rcfg.loop_cd_omega:.3f} "
            f"cd_ref={ctrl.rcfg.loop_cd_ref} attached_loras={n_attached})]",
            flush=True,
        )
        return loaded

    class LoopedQwen4ExpForCausalLM(BaseCausalLM):
        hf_to_vllm_mapper = WeightsMapper(
            orig_to_new_prefix={
                "model.language_model.": "model.",
                "model.visual.": None,
                "visual.": None,
                "mtp.": None,
            },
        )

        def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
            super().__init__(vllm_config=vllm_config, prefix=prefix)
            trunk = self.model.language_model if hasattr(self.model, "language_model") else self.model
            _attach_controller_to_trunk(self, trunk, vllm_config, prefix or "model")

        def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> set[str]:
            if hasattr(super(), "load_weights"):
                try:
                    loaded = set(super().load_weights(weights))
                    return _finalize_loop_weights(self, loaded)
                except Exception:
                    pass
            loader_kw: Dict[str, Any] = {}
            if ignored_missing_suffixes is not None:
                loader_kw["ignore_unexpected_suffixes"] = ignored_missing_suffixes.copy()
            loader = AutoWeightsLoader(self, **loader_kw)
            loaded = set(loader.load_weights(weights, mapper=self.hf_to_vllm_mapper))
            return _finalize_loop_weights(self, loaded)

        def reload_loop_adapter_inplace(self, ckpt_or_tensors, *, num_passes=None, cd_omega=None) -> int:
            return self.loop_controller.reload_loop_adapter_inplace(
                ckpt_or_tensors, num_passes=num_passes, cd_omega=cd_omega
            )

    if BaseCondGen is not None:
        class LoopedQwen4ExpForConditionalGeneration(BaseCondGen):
            def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
                super().__init__(vllm_config=vllm_config, prefix=prefix)
                lm = getattr(self, "language_model", self)
                trunk = lm.model if hasattr(lm, "model") else lm
                _attach_controller_to_trunk(self, trunk, vllm_config, f"{prefix}.language_model" if prefix else "language_model")

            def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> set[str]:
                loaded = set(super().load_weights(weights))
                return _finalize_loop_weights(self, loaded)

            def reload_loop_adapter_inplace(self, ckpt_or_tensors, *, num_passes=None, cd_omega=None) -> int:
                return self.loop_controller.reload_loop_adapter_inplace(
                    ckpt_or_tensors, num_passes=num_passes, cd_omega=cd_omega
                )
        LoopedCondGen = LoopedQwen4ExpForConditionalGeneration
    else:
        LoopedCondGen = LoopedQwen4ExpForCausalLM
    return LoopedQwen4ExpForCausalLM, LoopedCondGen


LoopedQwen4ExpForCausalLM, LoopedQwen4ExpForConditionalGeneration = _define_vllm_classes()
