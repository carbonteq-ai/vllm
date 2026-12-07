# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3.5's Gemma RMSNorm must give a row the same bits in any launch size.

The NVIDIA Qwen3.5 model normalizes with FlashInfer's Gemma kernels, which are
not batch invariant: a real 6,025-token AutomationBench prompt changed its
first-token logprob when its prefill was split at 5,760 tokens, because one row
of layer 0's post-attention norm came out different in the 265-row step. Under
VLLM_BATCH_INVARIANT the norm runs the Triton Gemma kernel (one program per row)
with a warp count that does not follow the row count; the default launch picks
16 warps up to 384 rows and 4 above, which reorders a row's reduction.
"""

import os

os.environ["VLLM_BATCH_INVARIANT"] = "1"

import pytest  # noqa: E402
import torch  # noqa: E402

from vllm.platforms import current_platform  # noqa: E402

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Qwen3.5 NVIDIA norm needs CUDA"
)

ROWS = 6025
TAIL = 265


@pytest.fixture(autouse=True)
def _batch_invariant_mode():
    from vllm.model_executor.determinism.batch_invariant import (
        enable_batch_invariant_mode,
    )

    enable_batch_invariant_mode()


@pytest.mark.parametrize("hidden", [1024, 2560, 4096])
@pytest.mark.parametrize("with_residual", [False, True])
def test_tail_rows_match_full_launch(hidden, with_residual):
    from vllm.models.qwen3_5.nvidia.model import Qwen3_5RMSNorm

    g = torch.Generator(device="cuda").manual_seed(hidden)
    x = torch.randn(ROWS, hidden, generator=g, device="cuda").bfloat16() * 3
    r = torch.randn(ROWS, hidden, generator=g, device="cuda").bfloat16() * 3
    norm = Qwen3_5RMSNorm(hidden, eps=1e-6).cuda()
    with torch.no_grad():
        norm.weight.copy_(torch.randn(hidden, generator=g, device="cuda") * 0.1)

    def run(a, b):
        if with_residual:
            out, res = norm(a.clone(), b.clone())
            return out, res
        return norm(a.clone()), None

    full_out, full_res = run(x, r)
    tail_out, tail_res = run(x[-TAIL:].contiguous(), r[-TAIL:].contiguous())
    assert torch.equal(full_out[-TAIL:], tail_out)
    if with_residual:
        assert torch.equal(full_res[-TAIL:], tail_res)


@pytest.mark.parametrize("with_residual", [False, True])
def test_row_counts_around_the_warp_switch_match(with_residual):
    from vllm.models.qwen3_5.nvidia.model import Qwen3_5RMSNorm

    hidden = 2560
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(1024, hidden, generator=g, device="cuda").bfloat16() * 3
    r = torch.randn(1024, hidden, generator=g, device="cuda").bfloat16() * 3
    norm = Qwen3_5RMSNorm(hidden, eps=1e-6).cuda()
    with torch.no_grad():
        norm.weight.copy_(torch.randn(hidden, generator=g, device="cuda") * 0.1)

    def first_row(m):
        if with_residual:
            out, res = norm(x[:m].clone(), r[:m].clone())
            return out[0], res[0]
        return norm(x[:m].clone())[0], None

    ref_out, ref_res = first_row(1)
    for m in (2, 128, 129, 384, 385, 1024):
        out, res = first_row(m)
        assert torch.equal(out, ref_out), m
        if with_residual:
            assert torch.equal(res, ref_res), m


def test_close_to_native_gemma_numerics():
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm
    from vllm.models.qwen3_5.nvidia.model import Qwen3_5RMSNorm

    hidden = 1024
    g = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randn(64, hidden, generator=g, device="cuda").bfloat16()
    w = torch.randn(hidden, generator=g, device="cuda") * 0.1
    ours = Qwen3_5RMSNorm(hidden, eps=1e-6).cuda()
    with set_current_vllm_config(VllmConfig()):
        ref = GemmaRMSNorm(hidden, eps=1e-6).cuda()
    with torch.no_grad():
        ours.weight.copy_(w)
        ref.weight.copy_(w)
    torch.testing.assert_close(
        ours(x.clone()), ref.forward_native(x.clone()), atol=2e-2, rtol=2e-2
    )
