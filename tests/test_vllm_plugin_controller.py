"""End-to-end CPU check of `LoopedQwen4ExpController`: every inference fast path vs the reference path.

A tiny stand-in decoder (attention-like `qkv_proj`/`o_proj`, a shared-expert MLP and a router, all
plain `nn.Linear` in bf16) runs inside `run_recurrent_trunk` with a random loop adapter (entry, 16-way
batched cross-pass mixers, pass-2 LoRAs, coda LoRAs + router LoRA). The reference build sets every
fast-path flag to False; the optimized build enables them. Outputs must agree within bf16 rounding.
Needs only `torch` + `safetensors` (vLLM is optional; without it the vLLM model classes are skipped).
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from vllm_looped_qwen4_exp.layers import SlicedLoRALinear
from vllm_looped_qwen4_exp.modeling_looped_qwen4_exp import (
    LoopedQwen4ExpController,
    VllmLoopNextRuntimeConfig,
)

HC, HID, R_ADAPT, R_LORA = 4, 64, 8, 4
STREAM = HC * HID
N_LAYERS, CORE_START, CORE_END, CODA = 8, 2, 6, 2
TEXT_CFG = SimpleNamespace(
    num_attention_heads=4,
    head_dim=16,
    num_key_value_heads=2,
    shared_expert_intermediate_size=48,
    num_experts=12,
)
Q_LOCAL = TEXT_CFG.num_attention_heads * TEXT_CFG.head_dim * 2  # q + gate, as in vLLM qwen4_exp
KV_LOCAL = TEXT_CFG.num_key_value_heads * TEXT_CFG.head_dim
O_IN = TEXT_CFG.num_attention_heads * TEXT_CFG.head_dim
INTER = TEXT_CFG.shared_expert_intermediate_size

# Fast-path switches on `VllmLoopNextRuntimeConfig` (each also has a `VLLM_LOOPED_*` env switch).
FAST_PATH_FLAGS = ("fused_mixers", "fused_entry", "stacked_lora", "merge_coda_lora")


class _TupleLinear(nn.Linear):
    """vLLM-style linear that returns `(output, output_bias)`."""

    def forward(self, x):
        return super().forward(x), None


class TinyDecoderLayer(nn.Module):
    def __init__(self, gen: torch.Generator) -> None:
        super().__init__()

        def lin(n_in, n_out, cls=nn.Linear):
            m = cls(n_in, n_out, bias=False)
            with torch.no_grad():
                m.weight.copy_(torch.randn(n_out, n_in, generator=gen) * n_in**-0.5)
            return m.to(torch.bfloat16)

        self.attn_hyper_connection = nn.Identity()
        self.mlp_hyper_connection = nn.Identity()
        self.self_attn = nn.Module()
        self.self_attn.qkv_proj = lin(HID, Q_LOCAL + 2 * KV_LOCAL, _TupleLinear)
        self.self_attn.o_proj = lin(O_IN, HID, _TupleLinear)
        self.mlp = nn.Module()
        self.mlp.shared_expert = nn.Module()
        self.mlp.shared_expert.gate_up_proj = lin(HID, 2 * INTER, _TupleLinear)
        self.mlp.shared_expert.down_proj = lin(INTER, HID, _TupleLinear)
        self.mlp.gate = lin(HID, TEXT_CFG.num_experts, _TupleLinear)
        self.register_buffer("expert_out", torch.randn(TEXT_CFG.num_experts, HID, generator=gen).to(torch.bfloat16))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = h.reshape(*h.shape[:-1], HC, HID).mean(-2)
        qkv, _ = self.self_attn.qkv_proj(x)
        q, gate = qkv[..., : O_IN], qkv[..., O_IN:Q_LOCAL]
        v = qkv[..., Q_LOCAL + KV_LOCAL :]
        attn = q * torch.sigmoid(gate) * v.mean(-1, keepdim=True)
        o, _ = self.self_attn.o_proj(attn)
        gu, _ = self.mlp.shared_expert.gate_up_proj(x)
        d, _ = self.mlp.shared_expert.down_proj(F.silu(gu[..., :INTER]) * gu[..., INTER:])
        logits, _ = self.mlp.gate(x)
        routed = torch.softmax(logits.float(), dim=-1).to(x.dtype) @ self.expert_out
        upd = o + d + routed
        return h + 0.25 * upd.repeat(*([1] * (upd.ndim - 1)), HC)


def _lora(t, key, n_in, n_out, gen, n_slots=3):
    t[f"{key}.lora_a"] = torch.randn(R_LORA, n_in, generator=gen) * n_in**-0.5
    t[f"{key}.lora_b"] = torch.randn(n_out, R_LORA, generator=gen) * 0.05
    t[f"{key}.pass_delta"] = torch.randn(n_slots, R_LORA, generator=gen) * 0.1
    t[f"{key}.rem_delta"] = torch.randn(n_slots, R_LORA, generator=gen) * 0.1


def make_adapter(gen: torch.Generator):
    t = {}
    t["workspace_entry.norm_s.weight"] = torch.randn(HC, HID, generator=gen) * 0.2
    t["workspace_entry.norm_a.weight"] = torch.randn(HC, HID, generator=gen) * 0.2
    t["workspace_entry.entry_a"] = torch.randn(R_ADAPT, 2 * STREAM, generator=gen) * (2 * STREAM) ** -0.5
    t["workspace_entry.entry_b"] = torch.randn(STREAM, R_ADAPT, generator=gen) * R_ADAPT**-0.5
    for k in ("g_state_base", "g_mix_base"):
        t[f"workspace_entry.{k}"] = torch.randn(HC, HID, generator=gen) * 0.3
    for k in ("g_state_pass", "g_state_rem", "g_mix_pass", "g_mix_rem"):
        t[f"workspace_entry.{k}"] = torch.randn(3, HC, HID, generator=gen) * 0.05
    for lid in range(CORE_START, CORE_END):
        p = f"cross_pass_mixers.{lid}."
        t[p + "norm.weight"] = torch.randn(HC, HID, generator=gen) * 0.2
        t[p + "mix_a"] = torch.randn(R_ADAPT, STREAM, generator=gen) * STREAM**-0.5
        t[p + "mix_b"] = torch.randn(STREAM, R_ADAPT, generator=gen) * R_ADAPT**-0.5
        t[p + "gamma"] = torch.randn(HC, HID, generator=gen) * 0.1
        t[p + "delta_kappa"] = torch.randn(HC, HID, generator=gen) * 0.05
        for k in ("gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"):
            t[p + k] = torch.randn(3, HC, HID, generator=gen) * 0.02
    for lid in range(CORE_START, CORE_END + CODA):
        pfx = f"layers.{lid}"
        _lora(t, f"{pfx}.self_attn.q_proj", HID, Q_LOCAL, gen)
        _lora(t, f"{pfx}.self_attn.k_proj", HID, KV_LOCAL, gen)
        _lora(t, f"{pfx}.self_attn.v_proj", HID, KV_LOCAL, gen)
        _lora(t, f"{pfx}.self_attn.o_proj", O_IN, HID, gen)
        _lora(t, f"{pfx}.mlp.shared_expert.gate_proj", HID, INTER, gen)
        _lora(t, f"{pfx}.mlp.shared_expert.up_proj", HID, INTER, gen)
        _lora(t, f"{pfx}.mlp.shared_expert.down_proj", INTER, HID, gen)
        _lora(t, f"{pfx}.mlp.gate.lora_proj", HID, TEXT_CFG.num_experts, gen)
    return t


def build(adapter, *, fast: bool, num_passes: int = 2, mixer_source: str = "core_exit", seed: int = 5, merge=None,
          delta_rms_match: bool = False, control_t1: bool = False):
    gen = torch.Generator().manual_seed(seed)
    base = nn.ModuleList([TinyDecoderLayer(gen) for _ in range(N_LAYERS)])
    extra = [
        nn.ModuleList([TinyDecoderLayer(gen) for _ in range(CORE_START, CORE_END)])
        for _ in range(num_passes - 1)
    ]
    rcfg = VllmLoopNextRuntimeConfig(
        ckpt_path=None,
        num_passes=num_passes,
        max_trained_passes=4,
        core_start=CORE_START,
        core_end=CORE_END,
        hc_count=HC,
        hidden_size=HID,
        entry_rank=R_ADAPT,
        mixer_rank=R_ADAPT,
        mixer_layers=tuple(range(CORE_START, CORE_END)),
        mixer_source=mixer_source,
        s_hat_mode="mul_ref_rms",
        lora_rank=R_LORA,
        lora_alpha=8.0,
        coda_lora_rank=R_LORA,
        coda_lora_layers=CODA,
        gate_lora_rank=R_LORA,
        coda_gate_lora_rank=R_LORA,
        loop_cd_omega=0.0,
        loop_cd_ref="prev",
        loop_cd_rms_mode="global",
        delta_rms_match=delta_rms_match,
        control_t1=control_t1,
    )
    flags = {f: fast for f in FAST_PATH_FLAGS if any(f == fld.name for fld in dataclasses.fields(rcfg))}
    if merge is not None and "merge_coda_lora" in flags:
        flags["merge_coda_lora"] = merge
    rcfg = dataclasses.replace(rcfg, **flags)

    class _FinalMixer(nn.Module):
        def forward(self, h):
            return h.reshape(*h.shape[:-1], HC, HID).sum(-2)

    ctrl = LoopedQwen4ExpController(
        base_layers=base,
        extra_pass_layers=extra,
        final_mixer=_FinalMixer(),
        rcfg=rcfg,
        text_cfg=TEXT_CFG,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        defer_ckpt_load=True,
    )
    n = ctrl.reload_loop_adapter_inplace(adapter, num_passes=num_passes)
    assert n > 0
    return ctrl


def assert_fast_paths_active(ctrl):
    rc = ctrl.rcfg
    if getattr(rc, "fused_mixers", False):
        mixers = [m for md in ctrl.mixers for m in md.values()]
        assert mixers and all(m.folded for m in mixers)
        assert (ctrl.mixer_groups is not None) == (rc.mixer_source == "core_exit")
    if getattr(rc, "fused_entry", False):
        assert all(e.folded for e in ctrl.entries)
    if getattr(rc, "stacked_lora", False):
        wrappers = [m for m in ctrl.modules() if isinstance(m, SlicedLoRALinear)]
        assert wrappers and all(w._stacked for w in wrappers)
    if getattr(rc, "merge_coda_lora", False):
        assert ctrl._coda_merged


def run(ctrl, h):
    return ctrl.run_recurrent_trunk(h, lambda layer, x, lid: layer(x))


def _rel_err(a, b):
    return float((a.double() - b.double()).abs().max() / b.double().abs().max())


@pytest.mark.parametrize("mixer_source", ["core_exit", "layer_tap"])
def test_controller_fast_paths_match_reference(mixer_source):
    adapter = make_adapter(torch.Generator().manual_seed(11))
    h = (torch.randn(3, 11, STREAM, generator=torch.Generator().manual_seed(12))).to(torch.bfloat16)
    ctrl_opt = build(adapter, fast=True, mixer_source=mixer_source)
    assert_fast_paths_active(ctrl_opt)
    with torch.no_grad():
        ref = run(build(adapter, fast=False, mixer_source=mixer_source), h)
        opt = run(ctrl_opt, h)
        # Same model run fully in fp32 (reference path) = rounding-free yardstick for the bf16 error.
        ref32 = build(adapter, fast=False, mixer_source=mixer_source).float()
        # In fp32 the fp32-math fast paths differ from the reference only by fp32 rounding. (The coda merge is
        # left out here: merging rounds the merged weight to bf16 once, which the bf16 checks below cover.)
        opt32 = build(adapter, fast=True, mixer_source=mixer_source, merge=False).float()
        err32 = _rel_err(run(opt32, h.float()), run(ref32, h.float()))
    print(f"\n[{mixer_source}] fp32 optimized vs fp32 reference: {err32:.3e}")
    assert err32 < 1e-4, err32
    assert opt.shape == ref.shape and opt.dtype == ref.dtype
    err = _rel_err(opt, ref)
    print(f"\n[{mixer_source}] max rel diff optimized vs reference: {err:.3e}")
    assert err < 2.0**-5, err
    # The optimized path must not be meaningfully further from the fp32 result than the reference is.
    with torch.no_grad():
        exact = run(ref32, h.float())
    e_ref, e_opt = _rel_err(ref, exact), _rel_err(opt, exact)
    print(f"[{mixer_source}] vs fp32: reference {e_ref:.3e}, optimized {e_opt:.3e}")
    assert e_opt < 1.5 * e_ref + 2.0**-9


def test_controller_three_passes_with_loop_cd():
    """T=3: two extra passes (two mixer groups, two entries) plus LoopCD on the coda input."""
    adapter = make_adapter(torch.Generator().manual_seed(21))
    h = torch.randn(4, STREAM, generator=torch.Generator().manual_seed(22)).to(torch.bfloat16)
    ref = build(adapter, fast=False, num_passes=3)
    opt = build(adapter, fast=True, num_passes=3)
    for c in (ref, opt):
        c.rcfg.loop_cd_omega = 0.15
    with torch.no_grad():
        err = _rel_err(run(opt, h), run(ref, h))
    print(f"\n[T=3] max rel diff optimized vs reference: {err:.3e}")
    assert err < 2.0**-5, err


def test_coda_lora_merge_into_base_weights():
    adapter = make_adapter(torch.Generator().manual_seed(31))
    ctrl = build(adapter, fast=True)
    assert ctrl.rcfg.merge_coda_lora
    # Coda layers keep plain base linears (no wrappers), pass-2 layers keep their LoRA wrappers.
    for lid in range(CORE_END, N_LAYERS):
        layer = ctrl.base_layers[lid]
        for mod in (layer.self_attn.qkv_proj, layer.self_attn.o_proj, layer.mlp.gate,
                    layer.mlp.shared_expert.gate_up_proj, layer.mlp.shared_expert.down_proj):
            assert not isinstance(mod, SlicedLoRALinear)
    assert isinstance(ctrl.extra_pass_layers[0][0].self_attn.qkv_proj, SlicedLoRALinear)
    # Core base layers (shared with pass 2) are never modified.
    ref = build(adapter, fast=False)
    for lid in range(CORE_END):
        assert torch.equal(ctrl.base_layers[lid].self_attn.qkv_proj.weight, ref.base_layers[lid].self_attn.qkv_proj.weight)
    # Merged weights make hot reload unsafe: it must refuse instead of double-applying the delta.
    with pytest.raises(RuntimeError, match="VLLM_LOOPED_MERGE_CODA_LORA=0"):
        ctrl.reload_loop_adapter_inplace(adapter, num_passes=2)


def test_coda_merge_is_off_for_direct_users_and_on_for_serving(monkeypatch):
    assert VllmLoopNextRuntimeConfig().merge_coda_lora is False
    from vllm_looped_qwen4_exp.modeling_looped_qwen4_exp import resolve_vllm_loop_config

    monkeypatch.setenv("VLLM_LOOPED_CKPT", "zero")
    for k in ("VLLM_LOOPED_MERGE_CODA_LORA", "VLLM_LOOPED_FUSED_MIXERS", "VLLM_LOOPED_FUSED_ENTRY", "VLLM_LOOPED_STACKED_LORA"):
        monkeypatch.delenv(k, raising=False)
    cfg = SimpleNamespace(looped_qwen_next={"num_passes": 2})
    rc = resolve_vllm_loop_config(cfg)
    assert (rc.fused_mixers, rc.fused_entry, rc.stacked_lora, rc.merge_coda_lora) == (True, True, True, True)
    for k in ("VLLM_LOOPED_MERGE_CODA_LORA", "VLLM_LOOPED_FUSED_MIXERS", "VLLM_LOOPED_FUSED_ENTRY", "VLLM_LOOPED_STACKED_LORA"):
        monkeypatch.setenv(k, "0")
    rc = resolve_vllm_loop_config(cfg)
    assert (rc.fused_mixers, rc.fused_entry, rc.stacked_lora, rc.merge_coda_lora) == (False, False, False, False)


@pytest.mark.parametrize("delta_rms_match", [False, True])
def test_controller_delta_rms_match(delta_rms_match):
    """v4 `delta_rms_match` rescales mixer / entry deltas after the up-projection; the gate can't be folded."""
    adapter = make_adapter(torch.Generator().manual_seed(41))
    h = torch.randn(2, 9, STREAM, generator=torch.Generator().manual_seed(42))
    with torch.no_grad():
        ref = build(adapter, fast=False, delta_rms_match=delta_rms_match).float()
        opt = build(adapter, fast=True, merge=False, delta_rms_match=delta_rms_match).float()
        err = _rel_err(run(opt, h), run(ref, h))
    assert err < 1e-4, err


def test_controller_control_t1_merges_coda_and_matches():
    """`control_t1` (single pass + core and coda LoRAs on the base layers)."""
    adapter = make_adapter(torch.Generator().manual_seed(51))
    h = torch.randn(5, STREAM, generator=torch.Generator().manual_seed(52)).to(torch.bfloat16)
    ref = build(adapter, fast=False, num_passes=1, control_t1=True)
    opt = build(adapter, fast=True, num_passes=1, control_t1=True)
    assert opt._coda_merged
    with torch.no_grad():
        err = _rel_err(run(opt, h), run(ref, h))
    assert err < 2.0**-5, err
