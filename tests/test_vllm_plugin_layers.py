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
