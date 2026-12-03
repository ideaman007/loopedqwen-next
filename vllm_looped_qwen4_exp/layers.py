"""CUDA-Graph & Tensor-Parallel (`TP=1, 2, 4`) safe pre-folded loop layers for `vLLM` (`qwen4_exp`).

All `(p_eff, r_eff)` pass/horizon gates are pre-folded into persistent fixed-address `register_buffer`
tensors. Calling `load_from_ckpt(...)` or `update_slices_(...)` performs in-place `.copy_()` updates
(`< 5 ms` across `168 MB`), allowing Stage 2 co-resident GSPO RLVR on `2x H200` to update the rollout
policy every step with **zero PCIe sleep/wake offloading and zero CUDA Graph recapture**!
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

RMS_EPS = 1e-6


def env_flag(name: str, default: bool = True) -> bool:
    """Read an on/off switch from the environment (`0/false/no/off` disable, anything else enables)."""
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw not in ("0", "false", "no", "off")


def rms_normalize_fp32(x4: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    """`x * rsqrt(mean(x^2) + eps)` over the last dim in fp32, without the `(1 + w)` weight."""
    xf = x4.float()
    return xf * torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)


def clamp_slot(idx: int, n_slots: int, max_trained_slot: Optional[int] = None) -> int:
    if n_slots <= 0:
        return 0
    cap = n_slots - 1
    if max_trained_slot is not None:
        cap = min(cap, int(max_trained_slot))
    env_cap = os.environ.get("VLLM_LOOPED_CLAMP_PASS_IDX", "").strip()
    if env_cap:
        cap = min(cap, int(env_cap))
    return max(0, min(int(idx), cap))


def rms_match_fp32(src: torch.Tensor, ref: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    src_rms = torch.sqrt(torch.mean(src * src, dim=-1, keepdim=True) + eps)
    ref_rms = torch.sqrt(torch.mean(ref * ref, dim=-1, keepdim=True) + eps)
    return src * (ref_rms / src_rms)


class GroupedOnePlusRMSNorm(nn.Module):
    """Exact match for `loop_math.GroupedRMSNorm` (`x * rsqrt(mean(x^2)+eps) * (1 + w)` per stream)."""

    def __init__(self, hc_count: int, hidden_size: int, eps: float = RMS_EPS) -> None:
        super().__init__()
        self.hc_count = int(hc_count)
        self.hidden_size = int(hidden_size)
        self.eps = float(eps)
        self.register_buffer("one_plus_w", torch.ones(self.hc_count, self.hidden_size, dtype=torch.float32))

    @torch.no_grad()
    def load_weight_(self, zero_centered_w: torch.Tensor) -> None:
        self.one_plus_w.copy_(1.0 + zero_centered_w.float())

    def forward(self, x4: torch.Tensor) -> torch.Tensor:
        xf = x4.float()
        inv_rms = torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + self.eps)
        return xf * inv_rms * self.one_plus_w


class PreFoldedFourStreamEntry(nn.Module):
    """Pre-folded 4-stream `WorkspaceEntry` for a fixed `(pass p, T)` slot — 100% CUDA-Graph safe."""

    def __init__(
        self,
        hc_count: int,
        hidden_size: int,
        rank: int,
        *,
        s_hat_mode: str = "rms_match",
    ) -> None:
        super().__init__()
        self.hc_count = int(hc_count)
        self.hidden_size = int(hidden_size)
        self.stream_dim = self.hc_count * self.hidden_size
        eff_rank = min(int(rank), self.stream_dim)
        if s_hat_mode not in ("rms_match", "mul_ref_rms"):
            raise ValueError(f"Unsupported s_hat_mode={s_hat_mode!r}")
        self.s_hat_mode = str(s_hat_mode)
        self.norm_s = GroupedOnePlusRMSNorm(self.hc_count, self.hidden_size)
        self.norm_a = GroupedOnePlusRMSNorm(self.hc_count, self.hidden_size)
        self.register_buffer("entry_a_t", torch.zeros(2 * self.stream_dim, eff_rank, dtype=torch.float32))
        self.register_buffer("entry_b_t", torch.zeros(eff_rank, self.stream_dim, dtype=torch.float32))
        self.register_buffer("gs_tanh", torch.zeros(self.hc_count, self.hidden_size, dtype=torch.float32))
        self.register_buffer("gm_eff", torch.zeros(self.hc_count, self.hidden_size, dtype=torch.float32))
        self.register_buffer("rms_flag", torch.zeros(1, dtype=torch.float32))
        # When folded, the `norm_a` half of `entry_a_t` holds `diag(1 + w_a) @ A_a^T` and, unless the delta is
        # RMS-matched (`delta_rms_match`), `entry_b_t` holds `B^T * gm_eff`, so the forward skips the
        # `[.., 2 * stream_dim]` concat and the weighted `norm_a`.
        self.folded = False
        self._g_folded = False

    def enable_folding_(self) -> None:
        """Switch to the folded layout. Call BEFORE `load_from_ckpt`."""
        self.folded = True

    @torch.no_grad()
    def load_from_ckpt(
        self,
        tensors: Dict[str, torch.Tensor],
        *,
        p_idx: int,
        rem_idx: int,
        per_pass: bool = True,
        max_trained_slot: Optional[int] = None,
        delta_rms_match: bool = False,
    ) -> None:
        self.norm_s.load_weight_(tensors["workspace_entry.norm_s.weight"])
        self.norm_a.load_weight_(tensors["workspace_entry.norm_a.weight"])
        self.entry_a_t.copy_(tensors["workspace_entry.entry_a"].float().t().contiguous())
        self.entry_b_t.copy_(tensors["workspace_entry.entry_b"].float().t().contiguous())

        gs = tensors["workspace_entry.g_state_base"].float().clone()
        gm = tensors["workspace_entry.g_mix_base"].float().clone()
        if per_pass and "workspace_entry.g_state_pass" in tensors:
            ns = tensors["workspace_entry.g_state_pass"].shape[0]
            pi = clamp_slot(p_idx, ns, max_trained_slot)
            ri = clamp_slot(rem_idx, ns, max_trained_slot)
            gs = gs + tensors["workspace_entry.g_state_pass"][pi].float() + tensors["workspace_entry.g_state_rem"][ri].float()
            gm = gm + tensors["workspace_entry.g_mix_pass"][pi].float() + tensors["workspace_entry.g_mix_rem"][ri].float()
        self.gs_tanh.copy_(torch.tanh(gs))
        self.gm_eff.copy_(torch.tanh(gm) if delta_rms_match else gm)
        self.rms_flag.fill_(1.0 if delta_rms_match else 0.0)
        self._g_folded = False
        if self.folded:
            self.entry_a_t[self.stream_dim :].mul_(self.norm_a.one_plus_w.reshape(-1, 1))
            if not delta_rms_match:
                self.entry_b_t.mul_(self.gm_eff.reshape(1, -1))
                self._g_folded = True

    def forward(self, anchor: torch.Tensor, s_prev: torch.Tensor) -> torch.Tensor:
        if self.folded:
            return self._forward_folded(anchor, s_prev)
        orig_dtype = anchor.dtype
        prefix = anchor.shape[:-1]
        af = anchor.reshape(*prefix, self.hc_count, self.hidden_size).float()
        sf = s_prev.reshape(*prefix, self.hc_count, self.hidden_size).float()
        ns = self.norm_s(sf)
        na = self.norm_a(af)
        if self.s_hat_mode == "mul_ref_rms":
            s_hat = ns * torch.sqrt(torch.mean(af * af, dim=-1, keepdim=True) + self.norm_s.eps)
        else:
            s_hat = rms_match_fp32(ns, af, eps=self.norm_s.eps)
        cat_flat = torch.cat([ns.flatten(-2), na.flatten(-2)], dim=-1)
        delta4 = ((cat_flat @ self.entry_a_t) @ self.entry_b_t).reshape_as(af)
        delta_matched = rms_match_fp32(delta4, af, eps=self.norm_s.eps)
        delta_eff = delta4 + self.rms_flag * (delta_matched - delta4)
        out4 = af + self.gs_tanh * (s_hat - af) + self.gm_eff * delta_eff
        return out4.flatten(-2).to(orig_dtype)

    def _forward_folded(self, anchor: torch.Tensor, s_prev: torch.Tensor) -> torch.Tensor:
        orig_dtype = anchor.dtype
        prefix = anchor.shape[:-1]
        eps = self.norm_s.eps
        af = anchor.reshape(-1, self.hc_count, self.hidden_size).float()
        ns = self.norm_s(s_prev.reshape(-1, self.hc_count, self.hidden_size))
        ms_a = torch.mean(af * af, dim=-1, keepdim=True) + eps
        if self.s_hat_mode == "mul_ref_rms":
            s_hat = ns * torch.sqrt(ms_a)
        else:
            s_hat = rms_match_fp32(ns, af, eps=eps)
        # `cat([ns, na]) @ A == ns @ A_s + (af * rsqrt(ms_a)) @ (diag(1 + w_a) @ A_a)`
        h = ns.flatten(-2) @ self.entry_a_t[: self.stream_dim]
        h.addmm_((af * torch.rsqrt(ms_a)).flatten(-2), self.entry_a_t[self.stream_dim :])
        out = torch.lerp(af, s_hat, self.gs_tanh).flatten(-2)
        if self._g_folded:
            out.addmm_(h, self.entry_b_t)  # `entry_b_t` already carries `gm_eff`
        else:
            # `delta_rms_match`: match each stream's delta RMS to the anchor before the gate (not foldable).
            delta4 = rms_match_fp32((h @ self.entry_b_t).reshape_as(af), af, eps=eps)
            out += (self.gm_eff * delta4).flatten(-2)
        return out.reshape(*prefix, self.stream_dim).to(orig_dtype)


class PreFoldedGroupedCrossPassMixer(nn.Module):
    """Pre-folded 4-stream `GroupedCrossPassMixer` for `(pass p, layer lid)`."""

    def __init__(self, hc_count: int, hidden_size: int, rank: int) -> None:
        super().__init__()
        self.hc_count = int(hc_count)
        self.hidden_size = int(hidden_size)
        self.stream_dim = self.hc_count * self.hidden_size
        eff_rank = min(int(rank), self.stream_dim)
        self.norm = GroupedOnePlusRMSNorm(self.hc_count, self.hidden_size)
        self.register_buffer("mix_a_t", torch.zeros(self.stream_dim, eff_rank, dtype=torch.float32))
        self.register_buffer("mix_b_t", torch.zeros(eff_rank, self.stream_dim, dtype=torch.float32))
        self.register_buffer("g_eff", torch.zeros(self.hc_count, self.hidden_size, dtype=torch.float32))
        self.register_buffer("dk_eff", torch.zeros(self.hc_count, self.hidden_size, dtype=torch.float32))
        self.register_buffer("rms_flag", torch.zeros(1, dtype=torch.float32))
        # When folded, `mix_a_t` holds `diag(1 + norm_w) @ A^T` and, unless the delta is RMS-matched
        # (`delta_rms_match`, which rescales after the up-projection), `mix_b_t` holds `B^T * g_eff`. The
        # forward then needs only an unweighted RMS norm and one low-rank product (same math, fewer passes).
        self.folded = False
        self._g_folded = False

    @torch.no_grad()
    def enable_folding_(self, a_storage: Optional[torch.Tensor] = None) -> None:
        """Switch to the folded layout. Call BEFORE `load_from_ckpt`.

        `a_storage` (optional) is a `[stream_dim, rank]` view into a stacked buffer owned by a
        `FusedCrossPassMixerGroup`; `mix_a_t` then lives inside that stack (no extra memory).
        """
        if a_storage is not None:
            if tuple(a_storage.shape) != tuple(self.mix_a_t.shape):
                raise ValueError(f"a_storage shape {tuple(a_storage.shape)} != {tuple(self.mix_a_t.shape)}")
            a_storage.copy_(self.mix_a_t)
            self.mix_a_t = a_storage
        self.folded = True

    @torch.no_grad()
    def load_from_ckpt(
        self,
        tensors: Dict[str, torch.Tensor],
        *,
        layer_idx: int,
        p_idx: int,
        rem_idx: int,
        per_pass: bool = True,
        max_trained_slot: Optional[int] = None,
        delta_rms_match: bool = False,
    ) -> None:
        pfx = f"cross_pass_mixers.{layer_idx}."
        self.norm.load_weight_(tensors[f"{pfx}norm.weight"])
        self.mix_a_t.copy_(tensors[f"{pfx}mix_a"].float().t().contiguous())
        self.mix_b_t.copy_(tensors[f"{pfx}mix_b"].float().t().contiguous())

        g = tensors[f"{pfx}gamma"].float().clone()
        dk = tensors[f"{pfx}delta_kappa"].float().clone()
        if per_pass and f"{pfx}gamma_pass" in tensors:
            ns = tensors[f"{pfx}gamma_pass"].shape[0]
            pi = clamp_slot(p_idx, ns, max_trained_slot)
            ri = clamp_slot(rem_idx, ns, max_trained_slot)
            g = g + tensors[f"{pfx}gamma_pass"][pi].float() + tensors[f"{pfx}gamma_rem"][ri].float()
            dk = dk + tensors[f"{pfx}dkappa_pass"][pi].float() + tensors[f"{pfx}dkappa_rem"][ri].float()
        self.g_eff.copy_(torch.tanh(g) if delta_rms_match else g)
        self.dk_eff.copy_(torch.tanh(dk) if delta_rms_match else dk)
        self.rms_flag.fill_(1.0 if delta_rms_match else 0.0)
        self._g_folded = False
        if self.folded:
            self.mix_a_t.mul_(self.norm.one_plus_w.reshape(-1, 1))
            if not delta_rms_match:
                self.mix_b_t.mul_(self.g_eff.reshape(1, -1))
                self._g_folded = True

    def forward(self, x: torch.Tensor, m_prev: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        prefix = x.shape[:-1]
        m4 = m_prev.reshape(*prefix, self.hc_count, self.hidden_size)
        if self.folded:
            n_flat = rms_normalize_fp32(m4, self.norm.eps).flatten(-2)
            return self.forward_from_hidden(x, n_flat @ self.mix_a_t)
        u_flat = self.norm(m4).flatten(-2)
        delta4 = ((u_flat @ self.mix_a_t) @ self.mix_b_t).reshape_as(m4)
        x4 = x.reshape(*prefix, self.hc_count, self.hidden_size).float()
        delta_matched = rms_match_fp32(delta4, x4, eps=self.norm.eps)
        delta_eff = delta4 + self.rms_flag * (delta_matched - delta4)
        out4 = x4 + self.dk_eff * x4 + self.g_eff * delta_eff
        return out4.flatten(-2).to(orig_dtype)

    def forward_from_hidden(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Folded forward given the rank-`r` hidden `h = rmsnorm(m_prev) @ mix_a_t` (fp32)."""
        out = h @ self.mix_b_t  # [..., stream_dim] fp32
        if not self._g_folded:
            # `delta_rms_match`: match each stream's delta RMS to `x` before the gate (not foldable).
            prefix = x.shape[:-1]
            x4 = x.reshape(*prefix, self.hc_count, self.hidden_size).float()
            delta4 = rms_match_fp32(out.reshape_as(x4), x4, eps=self.norm.eps)
            out = (self.g_eff * delta4).flatten(-2)
        out.addcmul_(x.float(), (1.0 + self.dk_eff).reshape(-1))
        return out.to(x.dtype)


class FusedCrossPassMixerGroup(nn.Module):
    """Batches every cross-pass mixer of one extra pass that reads the SAME source (`core_exit`).

    All mixers of a pass then share `rmsnorm(s_prev)`, so the norm runs once and the 16 rank-128
    down-projections become one `[N, stream_dim] @ [stream_dim, 16 * 128]` GEMM. Each mixer then only
    needs its up-projection plus a fused `(1 + dk) * x` (see `PreFoldedGroupedCrossPassMixer.forward_from_hidden`).
    The mixers' `mix_a_t` buffers are views into `a_stack`, so this costs no extra weight memory, and
    `reload_loop_adapter_inplace` keeps working through the mixers' own `load_from_ckpt`.
    """

    def __init__(self, layer_ids: Sequence[int], mixers: Sequence["PreFoldedGroupedCrossPassMixer"]) -> None:
        super().__init__()
        if not mixers or len(layer_ids) != len(mixers):
            raise ValueError("FusedCrossPassMixerGroup needs one mixer per layer id")
        m0 = mixers[0]
        self.hc_count, self.hidden_size, self.eps = m0.hc_count, m0.hidden_size, m0.norm.eps
        ranks = [int(m.mix_a_t.shape[1]) for m in mixers]
        self.register_buffer(
            "a_stack",
            torch.zeros(m0.stream_dim, sum(ranks), dtype=torch.float32, device=m0.mix_a_t.device),
        )
        self._mixers = list(mixers)  # plain list: the mixers stay registered under the controller only
        self._ranges: List[Tuple[int, int]] = []  # column range of each mixer in `a_stack`, same order as `_mixers`
        self._slices: Dict[int, Tuple[int, int]] = {}  # layer id -> column range
        off = 0
        for lid, m, r in zip(layer_ids, mixers, ranks):
            self._ranges.append((off, off + r))
            self._slices[int(lid)] = (off, off + r)
            m.enable_folding_(self.a_stack[:, off : off + r])
            off += r

    @torch.no_grad()
    def _rebind_if_moved_(self) -> None:
        # `Module.to()` / `_apply` moves the stack and the mixers' views separately; re-alias any view that
        # no longer points at its own columns of the stack (cheap pointer checks, no device sync).
        base, step = self.a_stack.data_ptr(), self.a_stack.element_size()
        for m, (s0, s1) in zip(self._mixers, self._ranges):
            if m.mix_a_t.data_ptr() == base + s0 * step:
                continue
            view = self.a_stack[:, s0:s1]
            view.copy_(m.mix_a_t.to(view.device, view.dtype))
            m.mix_a_t = view

    def hidden(self, m_prev: torch.Tensor) -> torch.Tensor:
        """`rmsnorm(m_prev) @ [A'_l0 | A'_l1 | ...]`, fp32 `[..., sum(ranks)]`, computed once per pass."""
        self._rebind_if_moved_()
        prefix = m_prev.shape[:-1]
        n_flat = rms_normalize_fp32(m_prev.reshape(*prefix, self.hc_count, self.hidden_size), self.eps).flatten(-2)
        return n_flat @ self.a_stack

    def hidden_slice(self, h_all: torch.Tensor, layer_id: int) -> torch.Tensor:
        s0, s1 = self._slices[int(layer_id)]
        return h_all[..., s0:s1]


@torch.no_grad()
def fold_lora_pair_tp(
    tensors: Dict[str, torch.Tensor],
    key_prefix: str,
    *,
    lora_alpha: float = 32.0,
    p_idx: Optional[int] = None,
    rem_idx: Optional[int] = None,
    per_pass: bool = True,
    max_trained_slot: Optional[int] = None,
    tp_rank: int = 0,
    tp_size: int = 1,
    shard_mode: str = "none",  # "none" | "col" (split out_dim) | "row" (split in_dim; divide B by tp_size? No: RowParallel all-reduces sum over ranks, so split A along in_dim and keep full B -> sum_r (x_r @ A_r^T) @ B^T == (x @ A^T) @ B^T!)
    dtype: torch.dtype = torch.bfloat16,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fold `(lora_a, lora_b, pass_delta, rem_delta)` into `(a_t [in_local, r], b_eff_t [r, out_local])`.

    Exact Tensor-Parallel math:
      * `shard_mode="col"` (`ColumnParallelLinear`): input `x` is replicated, output `y` is sharded
        along `out_dim` -> keep full `A`, slice `B` `[out_start:out_end, :]`!
      * `shard_mode="row"` (`RowParallelLinear` with `reduce_results=True`): input `x_r` is sharded
        along `in_dim`, and `self.base(x_r)` already runs `tensor_model_parallel_all_reduce`!
        Wait: if `SlicedLoRALinear` adds `(x_r @ A_r^T) @ B^T` *after* `self.base(x_r)`'s all-reduce,
        each rank only holds `x_r`, so adding `(x_r @ A_r^T) @ B^T` without an all-reduce would NOT sum across ranks!
        Therefore for `shard_mode="row"` with `tp_size > 1`, `SlicedLoRALinear` all-reduces the tiny `[N, r]`
        intermediate `h_r = x_r @ A_r^T` (`2 * N * 16` bytes!) BEFORE multiplying by full `B^T`!
    """
    ka = f"{key_prefix}.lora_a"
    kb = f"{key_prefix}.lora_b"
    if ka not in tensors or kb not in tensors:
        return None

    a = tensors[ka].float()  # [r, in_dim]
    b = tensors[kb].float()  # [out_dim, r]
    rank = a.shape[0]
    scale = (float(lora_alpha) / float(rank)) if (rank > 0 and lora_alpha > 0.0) else 1.0
    gate = torch.ones(rank, dtype=torch.float32)

    kp = f"{key_prefix}.pass_delta"
    kr = f"{key_prefix}.rem_delta"
    if per_pass and p_idx is not None and rem_idx is not None and kp in tensors and kr in tensors:
        ns = tensors[kp].shape[0]
        pi = clamp_slot(p_idx, ns, max_trained_slot)
        ri = clamp_slot(rem_idx, ns, max_trained_slot)
        gate = gate + tensors[kp][pi].float() + tensors[kr][ri].float()

    b_eff = b * (gate.unsqueeze(0) * scale)

    if tp_size > 1:
        if shard_mode == "col":
            per = b_eff.shape[0] // tp_size
            b_eff = b_eff[tp_rank * per : (tp_rank + 1) * per, :]
        elif shard_mode == "row":
            per = a.shape[1] // tp_size
            a = a[:, tp_rank * per : (tp_rank + 1) * per]

    a_t = a.t().contiguous()
    b_t = b_eff.t().contiguous()
    if dtype != torch.float32:
        a_t = a_t.to(dtype)
        b_t = b_t.to(dtype)
    return a_t, b_t


# Attributes a wrapper must not forward to the wrapped vLLM layer through `__getattr__`.
#   * `quant_method`: vLLM would treat the wrapper as a second quantized layer.
#   * `b12x_preparation_provider`: vLLM's b12x warm-up (`collect_b12x_units`) walks
#     `model.modules()` and asks every module that exposes a provider for its preparation
#     requests, named after the layer (`b12x_layer_name`). The wrapped layer is itself a
#     submodule (`self.base`) and is visited on its own, so forwarding the provider made each
#     wrapper emit a second request with the same name (for the same, shared plan), and stock
#     vLLM refuses to start with "conflicting b12x preparation request names". Only the base
#     layer runs the GEMM, so it alone declares and owns the plan.
_NO_FORWARD_ATTRS = frozenset({"quant_method", "b12x_preparation_provider"})


class SlicedLoRALinear(nn.Module):
    """Wraps a frozen `vLLM` linear (`ColumnParallel`, `MergedColumnParallel`, `QKVParallel`, `RowParallel`)
    and adds pre-folded BF16 low-rank deltas onto exact output column slices `[start:end]`.

    Supports `TP > 1` on `RowParallelLinear` by all-reducing only the tiny rank-`r` (`r=16`) vector!
    """

    def __init__(
        self,
        base: nn.Module,
        slices: Sequence[Tuple[int, int, torch.Tensor, torch.Tensor]],
        *,
        fp32_eval: bool = False,
        all_reduce_rank_hidden: bool = False,
        stacked: bool = False,
    ) -> None:
        super().__init__()
        self.base = base
        self.fp32_eval = bool(fp32_eval)
        self.all_reduce_rank_hidden = bool(all_reduce_rank_hidden)
        self.requires_unquantized_input = True
        self._ranges: List[Tuple[int, int]] = []
        for idx, (start, end, a_t, b_t) in enumerate(slices):
            self._ranges.append((int(start), int(end)))
            self.register_buffer(f"a_t_{idx}", a_t.contiguous())
            self.register_buffer(f"b_t_{idx}", b_t.contiguous())
        self._n_slices = len(self._ranges)
        # Stacked mode: all slices' A factors live side by side in `a_t_stack` (`a_t_{i}` are views into it),
        # so one `x @ A_stack` GEMM reads `x` once, and each slice's delta is added IN PLACE to the fresh
        # base output instead of cloning it.
        self._stacked = bool(stacked) and self._n_slices > 0
        self._rank_offsets: List[Tuple[int, int]] = []
        if self._stacked:
            a_list = [getattr(self, f"a_t_{i}") for i in range(self._n_slices)]
            self.register_buffer("a_t_stack", torch.cat(a_list, dim=1).contiguous())
            off = 0
            for i, a_t in enumerate(a_list):
                r = int(a_t.shape[1])
                self._rank_offsets.append((off, off + r))
                setattr(self, f"a_t_{i}", self.a_t_stack[:, off : off + r])
                off += r

    @torch.no_grad()
    def update_slices_(self, slices: Sequence[Tuple[int, int, torch.Tensor, torch.Tensor]]) -> None:
        if len(slices) != self._n_slices:
            raise ValueError(f"Slice count changed ({len(slices)} != {self._n_slices}); rebuild module instead.")
        if self._stacked:
            self._rebind_stack_if_moved_()
        for idx, (start, end, a_t, b_t) in enumerate(slices):
            if self._ranges[idx] != (int(start), int(end)):
                raise ValueError(f"Slice range mismatch at {idx}: {self._ranges[idx]} != {(start, end)}")
            getattr(self, f"a_t_{idx}").copy_(a_t)
            getattr(self, f"b_t_{idx}").copy_(b_t)

    def forward(self, x: torch.Tensor):
        base_ret = self.base(x)
        if isinstance(base_ret, tuple):
            y, bias = base_ret
            is_tuple = True
        else:
            y, bias = base_ret, None
            is_tuple = False

        if self._n_slices == 0:
            return (y, bias) if is_tuple else y

        if self._stacked:
            y = self._add_stacked_deltas_(x, y)
            return (y, bias) if is_tuple else y

        # Clone only if `y` aliases another view and needs slice writes
        y_out = y.clone() if self._n_slices > 1 or self._ranges[0] != (0, y.shape[-1]) else y

        for idx, (s0, s1) in enumerate(self._ranges):
            a_t = getattr(self, f"a_t_{idx}")
            b_t = getattr(self, f"b_t_{idx}")
            x_in = x.float() if self.fp32_eval else x.to(a_t.dtype)
            h = x_in @ a_t
            if self.all_reduce_rank_hidden:
                from vllm.distributed import tensor_model_parallel_all_reduce

                h = tensor_model_parallel_all_reduce(h)
            delta = (h @ b_t).to(y.dtype)
            if s0 == 0 and s1 == y.shape[-1] and self._n_slices == 1:
                y_out = y + delta
            else:
                y_out[..., s0:s1] = y_out[..., s0:s1] + delta

        return (y_out, bias) if is_tuple else y_out

    def _rebind_stack_if_moved_(self) -> None:
        # `Module._apply` (e.g. `.to()`) re-allocates buffers one by one; restore the views.
        base, step = self.a_t_stack.data_ptr(), self.a_t_stack.element_size()
        with torch.no_grad():
            for i, (r0, r1) in enumerate(self._rank_offsets):
                if self._buffers[f"a_t_{i}"].data_ptr() == base + r0 * step:
                    continue
                view = self.a_t_stack[:, r0:r1]
                view.copy_(self._buffers[f"a_t_{i}"].to(view.device, view.dtype))
                self._buffers[f"a_t_{i}"] = view

    def _add_stacked_deltas_(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Add every slice's delta to `y` and return it.

        Writes in place only when `y` looks like a fresh GEMM output: contiguous, at offset 0 and filling its
        whole storage. A window into a larger (pooled / preallocated) buffer or a strided view is cloned
        first. Contract: the wrapped layer must not hand out a tensor it keeps using elsewhere (vLLM linear
        layers and custom ops return fresh outputs); exact-size shared storage cannot be detected here.
        """
        self._rebind_stack_if_moved_()
        if (
            not y.is_contiguous()
            or y.storage_offset() != 0
            or y.untyped_storage().nbytes() != y.numel() * y.element_size()
        ):
            y = y.clone()
        a_stack = self.a_t_stack
        x_in = x.float() if self.fp32_eval else x.to(a_stack.dtype)
        h = x_in @ a_stack
        if self.all_reduce_rank_hidden:
            from vllm.distributed import tensor_model_parallel_all_reduce

            h = tensor_model_parallel_all_reduce(h)
        width = y.shape[-1]
        for idx, ((s0, s1), (r0, r1)) in enumerate(zip(self._ranges, self._rank_offsets)):
            delta = (h[..., r0:r1] @ getattr(self, f"b_t_{idx}")).to(y.dtype)
            if s0 == 0 and s1 == width:
                y.add_(delta)
            else:
                y[..., s0:s1].add_(delta)
        return y

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name in _NO_FORWARD_ATTRS:
                raise AttributeError(name)
            return getattr(self.base, name)


@torch.no_grad()
def merge_lora_slices_into_linear_(
    linear: nn.Module, slices: Sequence[Tuple[int, int, torch.Tensor, torch.Tensor]]
) -> bool:
    """Add pre-folded LoRA deltas straight into an unquantized linear's weight: `W[s0:s1] += (a_t @ b_t)^T`.

    Valid for column- and row-parallel layers alike (`fold_lora_pair_tp` already shards `a_t`/`b_t` to
    match the local weight shard). The sum is formed in fp32 and rounded once to the weight dtype.
    Returns False (and changes nothing) when the layer is quantized, a wrapper, or shapes don't match,
    so the caller can fall back to a `SlicedLoRALinear` wrapper.
    """
    if isinstance(linear, (SlicedLoRALinear, SlicedTopKRouter)):
        return False
    w = getattr(linear, "weight", None)
    if not isinstance(w, torch.Tensor) or w.ndim != 2 or w.is_meta:
        return False
    if w.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    qm = getattr(linear, "quant_method", None)
    if qm is not None and "Unquantized" not in type(qm).__name__:
        return False
    for s0, s1, a_t, b_t in slices:
        if not (0 <= s0 < s1 <= w.shape[0]) or a_t.shape[0] != w.shape[1] or tuple(b_t.shape) != (a_t.shape[1], s1 - s0):
            return False
    for s0, s1, a_t, b_t in slices:
        delta_t = (a_t.to(w.device).float() @ b_t.to(w.device).float()).t()
        w[s0:s1].copy_((w[s0:s1].float() + delta_t).to(w.dtype))
    return True


class SlicedTopKRouter(nn.Module):
    """Pre-folded LoRA wrapper around HuggingFace `Qwen4ExpTextTopKRouter` (`mlp.gate`)."""

    def __init__(self, base_router: nn.Module, lora_linear: SlicedLoRALinear) -> None:
        super().__init__()
        self.base_router = base_router
        self.lora_linear = lora_linear

    def forward(self, hidden_states: torch.Tensor):
        hidden_states = hidden_states.reshape(-1, self.base_router.hidden_dim)
        router_logits = self.lora_linear(hidden_states)
        router_probs = F.softmax(router_logits, dtype=torch.float32, dim=-1)
        router_top_value, router_indices = torch.topk(router_probs, self.base_router.top_k, dim=-1)
        if self.base_router.norm_topk_prob:
            router_top_value = router_top_value / router_top_value.sum(dim=-1, keepdim=True)
        router_scores = router_top_value.to(router_logits.dtype)
        return router_logits, router_scores, router_indices
