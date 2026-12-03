"""Check the LoRA wrapper against vLLM's real b12x preparation walk (skipped without a b12x vLLM build).

Runs on CPU: it only uses `vllm.model_executor.warmup.b12x_prepare._units_from_modules` and the
`B12xWorkload` / `B12xPreparationUnit` dataclasses, never a kernel.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

b12x_prepare = pytest.importorskip("vllm.model_executor.warmup.b12x_prepare")
b12x_utils = pytest.importorskip("vllm.utils.b12x")

from vllm_looped_qwen4_exp.layers import SlicedLoRALinear  # noqa: E402


class _Provider:
    def get_b12x_preparation_units(self, module, workload):
        return [
            b12x_utils.B12xPreparationUnit(
                name="linear.bf16_gemv", key=module.b12x_layer_name, requests=(), stage=workload.stage
            )
        ]


def _base(name: str) -> nn.Linear:
    lin = nn.Linear(8, 12, bias=False)
    lin.b12x_layer_name = name
    b12x_utils.set_b12x_preparation_provider(lin, _Provider())
    return lin


def test_units_from_modules_sees_each_base_layer_once():
    shared = _base("model.layers.20.linear_attn.in_proj_qkvz")
    coda = _base("model.layers.33.linear_attn.in_proj_qkvz")
    sl = lambda base: SlicedLoRALinear(  # noqa: E731
        base, [(0, 6, torch.randn(8, 2), torch.randn(2, 6)), (6, 12, torch.randn(8, 2), torch.randn(2, 6))]
    )
    model = nn.ModuleDict(
        {
            "pass1": shared,  # pass-1 layer uses the base projection directly
            "pass2": sl(shared),  # pass-2 layer wraps the same, shared projection
            "coda": sl(coda),  # coda layer wraps its own projection
        }
    )
    workload = b12x_utils.B12xWorkload(
        stage="weights",
        token_counts=(1, 2),
        fixed_token_counts=(1, 2),
        output_dtype=torch.bfloat16,
        max_tokens=8,
        max_seqs=2,
        max_model_len=64,
    )
    keys = [u.key for u in b12x_prepare._units_from_modules(model, workload)]
    assert sorted(keys) == sorted(
        ["model.layers.20.linear_attn.in_proj_qkvz", "model.layers.33.linear_attn.in_proj_qkvz"]
    )
