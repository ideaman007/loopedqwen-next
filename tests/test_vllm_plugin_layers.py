"""CPU unit tests for `vllm_looped_qwen4_exp.layers` that need only `torch` (no vLLM, no GPU).

Run: `python -m pytest tests/test_vllm_plugin_layers.py -q`
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

# Import `layers.py` directly so the test does not depend on the package `__init__` or vLLM.
_LAYERS_PATH = Path(__file__).resolve().parents[1] / "vllm_looped_qwen4_exp" / "layers.py"
_spec = importlib.util.spec_from_file_location("_looped_layers_under_test", _LAYERS_PATH)
L = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = L
_spec.loader.exec_module(L)


# ---------------------------------------------------------------------------------------------
# b12x preparation provider must not be forwarded by the LoRA wrapper
# ---------------------------------------------------------------------------------------------


class _FakeProvider:
    """Mimics vLLM's b12x providers: one request per layer, named after `b12x_layer_name`."""

    def get_b12x_preparation_units(self, module, workload):
        return [f"linear.bf16_gemv.{module.b12x_layer_name}.m1"]


class _FakeB12xLinear(nn.Linear):
    def __init__(self, n_in: int, n_out: int, name: str) -> None:
        super().__init__(n_in, n_out, bias=False)
        self.b12x_layer_name = name
        self.b12x_bf16_gemv_plans = {}
        # vLLM stores the provider with `object.__setattr__` (`set_b12x_preparation_provider`).
        object.__setattr__(self, "b12x_preparation_provider", _FakeProvider())


def _collect_request_names(model: nn.Module):
    """Same walk as vLLM `b12x_prepare._units_from_modules` (dedup by module id)."""
    names, seen = [], set()
    for module in model.modules():
        if id(module) in seen:
            continue
        seen.add(id(module))
        hook = getattr(getattr(module, "b12x_preparation_provider", None), "get_b12x_preparation_units", None)
        if callable(hook):
            names.extend(hook(module, None))
    return names


def test_sliced_lora_wrapper_does_not_duplicate_b12x_provider():
    torch.manual_seed(0)
    base = _FakeB12xLinear(8, 12, "model.layers.32.linear_attn.in_proj_qkvz")
    a0, b0 = torch.randn(8, 2), torch.randn(2, 6)
    a1, b1 = torch.randn(8, 2), torch.randn(2, 6)
    wrapped = L.SlicedLoRALinear(base, [(0, 6, a0, b0), (6, 12, a1, b1)])
    parent = nn.Module()
    parent.proj = wrapped  # the base is reachable as `parent.proj.base`

    names = _collect_request_names(parent)
    assert names == ["linear.bf16_gemv.model.layers.32.linear_attn.in_proj_qkvz.m1"]

    # Pass-through still works for everything else (plans stay shared with the base layer).
    assert wrapped.b12x_layer_name == base.b12x_layer_name
    assert wrapped.b12x_bf16_gemv_plans is base.b12x_bf16_gemv_plans
    assert wrapped.weight is base.weight
    with pytest.raises(AttributeError):
        _ = wrapped.b12x_preparation_provider
    with pytest.raises(AttributeError):
        _ = wrapped.quant_method


def test_shared_base_across_two_wrappers_yields_one_request():
    """Pass-2 layers wrap the SAME shared base projection as their own LoRA wrapper."""
    base = _FakeB12xLinear(8, 4, "model.layers.20.self_attn.o_proj")
    w_pass1 = L.SlicedLoRALinear(base, [(0, 4, torch.randn(8, 2), torch.randn(2, 4))])
    w_pass2 = L.SlicedLoRALinear(base, [(0, 4, torch.randn(8, 2), torch.randn(2, 4))])
    root = nn.ModuleDict({"a": w_pass1, "b": w_pass2})
    assert _collect_request_names(root) == ["linear.bf16_gemv.model.layers.20.self_attn.o_proj.m1"]


# ---------------------------------------------------------------------------------------------
# Random loop-adapter tensors in the plugin's normalized (`looped-qwen4-exp-v1`) key layout
# ---------------------------------------------------------------------------------------------

HC, HID, RANK, N_SLOTS = 4, 64, 8, 3
STREAM = HC * HID


def _rand(*shape, scale=1.0, gen=None):
    return torch.randn(*shape, generator=gen) * scale


def make_mixer_tensors(layer_ids, gen):
    t = {}
    for lid in layer_ids:
        p = f"cross_pass_mixers.{lid}."
        t[p + "norm.weight"] = _rand(HC, HID, scale=0.2, gen=gen)
        t[p + "mix_a"] = _rand(RANK, STREAM, scale=STREAM**-0.5, gen=gen)
        t[p + "mix_b"] = _rand(STREAM, RANK, scale=RANK**-0.5, gen=gen)
        t[p + "gamma"] = _rand(HC, HID, scale=0.1, gen=gen)
        t[p + "delta_kappa"] = _rand(HC, HID, scale=0.05, gen=gen)
        for k in ("gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"):
            t[p + k] = _rand(N_SLOTS, HC, HID, scale=0.02, gen=gen)
    return t


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).abs().max() / b.double().abs().max().clamp_min(1e-12))


# bf16 has 8 mantissa bits (ulp 2^-8 relative); one rounding flip per element per step is expected.
BF16_REL_TOL = 2.0 ** -6
FP32_REL_TOL = 1e-5


def _mixer_pair(layer_ids, tensors, *, fused: bool, drm: bool = False):
    mixers = nn.ModuleDict({str(l): L.PreFoldedGroupedCrossPassMixer(HC, HID, RANK) for l in layer_ids})
    group = None
    if fused:
        group = L.FusedCrossPassMixerGroup(layer_ids, [mixers[str(l)] for l in layer_ids])
    for l in layer_ids:
        mixers[str(l)].load_from_ckpt(tensors, layer_idx=l, p_idx=0, rem_idx=1, delta_rms_match=drm)
    return mixers, group


def _run_mixers(mixers, group, layer_ids, x, s_prev):
    h_all = group.hidden(s_prev) if group is not None else None
    for l in layer_ids:
        m = mixers[str(l)]
        x = m.forward_from_hidden(x, group.hidden_slice(h_all, l)) if group is not None else m(x, s_prev)
    return x


@pytest.mark.parametrize("drm", [False, True], ids=["plain", "delta_rms_match"])
@pytest.mark.parametrize("dtype,tol", [(torch.float32, FP32_REL_TOL), (torch.bfloat16, BF16_REL_TOL)])
def test_fused_mixer_group_matches_reference(dtype, tol, drm):
    gen = torch.Generator().manual_seed(1)
    lids = list(range(16, 32))
    tensors = make_mixer_tensors(lids, gen)
    ref, _ = _mixer_pair(lids, tensors, fused=False, drm=drm)
    fus, grp = _mixer_pair(lids, tensors, fused=True, drm=drm)
    x = _rand(2, 17, STREAM, gen=gen).to(dtype)
    s_prev = _rand(2, 17, STREAM, scale=3.0, gen=gen).to(dtype)
    y_ref = _run_mixers(ref, None, lids, x, s_prev)
    y_fus = _run_mixers(fus, grp, lids, x, s_prev)
    assert y_fus.dtype == dtype and y_fus.shape == y_ref.shape
    assert _rel_err(y_fus, y_ref) < tol
    # Folded mixers also work one at a time (`layer_tap` mixer source path).
    y_one = _run_mixers(fus, None, lids, x, s_prev)
    assert _rel_err(y_one, y_ref) < tol
    # Zero extra weight memory: each mixer's `mix_a_t` is a view into the group's stack.
    assert all(fus[str(l)].mix_a_t.data_ptr() >= grp.a_stack.data_ptr() for l in lids)


def test_fused_mixer_group_hot_reload_and_module_move():
    gen = torch.Generator().manual_seed(2)
    lids = [19, 23, 27, 31]
    fus, grp = _mixer_pair(lids, make_mixer_tensors(lids, gen), fused=True)
    # In-place adapter reload (RLVR path) must flow through to the stacked buffer.
    t2 = make_mixer_tensors(lids, gen)
    for l in lids:
        fus[str(l)].load_from_ckpt(t2, layer_idx=l, p_idx=1, rem_idx=0)
    ref = nn.ModuleDict({str(l): L.PreFoldedGroupedCrossPassMixer(HC, HID, RANK) for l in lids})
    for l in lids:
        ref[str(l)].load_from_ckpt(t2, layer_idx=l, p_idx=1, rem_idx=0)
    x, s = _rand(9, STREAM, gen=gen), _rand(9, STREAM, gen=gen)
    assert _rel_err(_run_mixers(fus, grp, lids, x, s), _run_mixers(ref, None, lids, x, s)) < FP32_REL_TOL
    # `Module._apply` (e.g. `.to(device)`) re-allocates buffers one by one; the group must re-alias.
    root = nn.ModuleDict({"mixers": fus, "group": grp})
    root._apply(lambda t: t.clone())
    assert _rel_err(_run_mixers(fus, grp, lids, x, s), _run_mixers(ref, None, lids, x, s)) < FP32_REL_TOL
    assert fus[str(lids[0])].mix_a_t.data_ptr() == grp.a_stack.data_ptr()


def make_entry_tensors(gen):
    t = {
        "workspace_entry.norm_s.weight": _rand(HC, HID, scale=0.2, gen=gen),
        "workspace_entry.norm_a.weight": _rand(HC, HID, scale=0.2, gen=gen),
        "workspace_entry.entry_a": _rand(RANK, 2 * STREAM, scale=(2 * STREAM) ** -0.5, gen=gen),
        "workspace_entry.entry_b": _rand(STREAM, RANK, scale=RANK**-0.5, gen=gen),
        "workspace_entry.g_state_base": _rand(HC, HID, scale=0.5, gen=gen),
        "workspace_entry.g_mix_base": _rand(HC, HID, scale=0.3, gen=gen),
    }
    for k in ("g_state_pass", "g_state_rem", "g_mix_pass", "g_mix_rem"):
        t[f"workspace_entry.{k}"] = _rand(N_SLOTS, HC, HID, scale=0.05, gen=gen)
    return t


@pytest.mark.parametrize("drm", [False, True], ids=["plain", "delta_rms_match"])
@pytest.mark.parametrize("s_hat_mode", ["mul_ref_rms", "rms_match"])
@pytest.mark.parametrize("dtype,tol", [(torch.float32, FP32_REL_TOL), (torch.bfloat16, BF16_REL_TOL)])
def test_folded_entry_matches_reference(s_hat_mode, dtype, tol, drm):
    gen = torch.Generator().manual_seed(3)
    tensors = make_entry_tensors(gen)
    ref = L.PreFoldedFourStreamEntry(HC, HID, RANK, s_hat_mode=s_hat_mode)
    fol = L.PreFoldedFourStreamEntry(HC, HID, RANK, s_hat_mode=s_hat_mode)
    fol.enable_folding_()
    for e in (ref, fol):
        e.load_from_ckpt(tensors, p_idx=0, rem_idx=1, delta_rms_match=drm)
    anchor = _rand(2, 13, STREAM, gen=gen).to(dtype)
    s_prev = _rand(2, 13, STREAM, scale=4.0, gen=gen).to(dtype)
    y_ref, y_fol = ref(anchor, s_prev), fol(anchor, s_prev)
    assert y_fol.dtype == dtype and y_fol.shape == y_ref.shape
    assert _rel_err(y_fol, y_ref) < tol
    # Hot reload with a different slot keeps the folded layout consistent.
    t2 = make_entry_tensors(gen)
    for e in (ref, fol):
        e.load_from_ckpt(t2, p_idx=1, rem_idx=0, delta_rms_match=not drm)
    assert _rel_err(fol(anchor, s_prev), ref(anchor, s_prev)) < tol


# ---------------------------------------------------------------------------------------------
# Stacked LoRA (one A GEMM, in-place adds) vs the per-slice clone path
# ---------------------------------------------------------------------------------------------


class _TupleBase(nn.Linear):
    def forward(self, x):
        return super().forward(x), None


def _lora_slices(widths, n_in, rank, gen, dtype):
    out, s0 = [], 0
    for w in widths:
        a = (_rand(n_in, rank, scale=n_in**-0.5, gen=gen)).to(dtype)
        b = (_rand(rank, w, scale=0.1, gen=gen)).to(dtype)
        out.append((s0, s0 + w, a, b))
        s0 += w
    return out


@pytest.mark.parametrize("widths", [[24], [16, 8], [12, 6, 6], [10, 6]])
@pytest.mark.parametrize("tuple_out", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_stacked_lora_matches_per_slice(widths, tuple_out, dtype):
    gen = torch.Generator().manual_seed(4)
    n_in, n_out = 32, 24  # `[10, 6]` leaves the last 8 output columns without a LoRA slice
    base = (_TupleBase if tuple_out else nn.Linear)(n_in, n_out, bias=False).to(dtype)
    slices = _lora_slices(widths, n_in, 4, gen, dtype)
    ref = L.SlicedLoRALinear(base, slices)
    stk = L.SlicedLoRALinear(base, slices, stacked=True)
    x = _rand(3, 7, n_in, gen=gen).to(dtype)
    with torch.no_grad():
        y_ref, y_stk = ref(x), stk(x)
        if tuple_out:
            assert y_stk[1] is None
            y_ref, y_stk = y_ref[0], y_stk[0]
        assert y_stk.dtype == dtype
        assert _rel_err(y_stk, y_ref) < (FP32_REL_TOL if dtype == torch.float32 else BF16_REL_TOL)
        # Hot reload of the slices writes through the views into the stack.
        new = _lora_slices(widths, n_in, 4, gen, dtype)
        ref.update_slices_(new)
        stk.update_slices_(new)
        y_ref, y_stk = ref(x), stk(x)
        if tuple_out:
            y_ref, y_stk = y_ref[0], y_stk[0]
        assert _rel_err(y_stk, y_ref) < (FP32_REL_TOL if dtype == torch.float32 else BF16_REL_TOL)


def test_stacked_lora_survives_module_apply():
    gen = torch.Generator().manual_seed(5)
    base = nn.Linear(16, 12, bias=False)
    slices = _lora_slices([8, 4], 16, 2, gen, torch.float32)
    ref = L.SlicedLoRALinear(base, slices)
    stk = L.SlicedLoRALinear(base, slices, stacked=True)
    stk._apply(lambda t: t.clone())
    new = _lora_slices([8, 4], 16, 2, gen, torch.float32)
    ref.update_slices_(new)
    stk.update_slices_(new)
    x = _rand(5, 16, gen=gen)
    with torch.no_grad():
        assert _rel_err(stk(x), ref(x)) < FP32_REL_TOL
    assert stk.a_t_0.data_ptr() == stk.a_t_stack.data_ptr()


def test_stacked_lora_never_writes_into_a_pooled_output():
    """A base layer that returns a window of a persistent buffer must not see that buffer modified."""

    class _PooledBase(nn.Linear):
        def __init__(self):
            super().__init__(8, 6, bias=False)
            self.pool = torch.zeros(64, 6)

        def forward(self, x):
            out = self.pool[: x.shape[0]]
            out.copy_(super().forward(x))
            return out

    gen = torch.Generator().manual_seed(6)
    base = _PooledBase()
    slices = _lora_slices([4, 2], 8, 2, gen, torch.float32)
    ref = L.SlicedLoRALinear(base, slices)
    stk = L.SlicedLoRALinear(base, slices, stacked=True)
    x = _rand(5, 8, gen=gen)
    with torch.no_grad():
        y_ref = ref(x).clone()
        y_stk = stk(x)
        assert _rel_err(y_stk, y_ref) < FP32_REL_TOL
        assert torch.equal(base.pool[:5], nn.functional.linear(x, base.weight))  # pool still holds the base output


def test_stacked_lora_clones_strided_outputs():
    """A base layer returning a transposed (strided) view of a buffer it keeps must not be written."""

    class _StridedBase(nn.Linear):
        def forward(self, x):
            self.keep = (x @ self.weight.t()).t().contiguous()  # [out, N], kept by the layer
            return self.keep.t()  # strided view, storage size == numel

    gen = torch.Generator().manual_seed(7)
    base = _StridedBase(8, 6, bias=False)
    slices = _lora_slices([4, 2], 8, 2, gen, torch.float32)
    ref, stk = L.SlicedLoRALinear(base, slices), L.SlicedLoRALinear(base, slices, stacked=True)
    x = _rand(5, 8, gen=gen)
    with torch.no_grad():
        y_ref = ref(x).clone()
        y_stk = stk(x)
        assert _rel_err(y_stk, y_ref) < FP32_REL_TOL
        assert torch.equal(base.keep.t(), nn.functional.linear(x, base.weight))
