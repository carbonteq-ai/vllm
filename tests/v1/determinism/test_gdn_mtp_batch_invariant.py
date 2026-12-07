# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A draft-verify row of the fused GDN MTP kernel must not depend on its batch.

Qwen3.5 verifies DFlash drafts through the fused GDN MTP decode. The CUDA op
splits each value head over 1, 2 or 4 CTAs by request count on SM90+, so a
request got different bits alone than in a batch (1-2 of 24 requests on an
RTX PRO 6000) and batched rollouts drifted from single-request ones at the
second token. Batch-invariant mode uses the Triton port with one value tile
per head, whose rows match in any batch.
"""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="fused GDN MTP decode needs CUDA"
)


def _inputs(num_reqs: int, width: int, H: int, HV: int, seed: int = 0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    K = V = 128
    tokens = num_reqs * width
    slots = num_reqs * width + 1

    def rnd(*shape, dtype=torch.bfloat16, scale=1.0):
        return (scale * torch.randn(*shape, generator=g, device="cuda")).to(dtype)

    ba = rnd(tokens, 2 * HV)
    b, a = ba.chunk(2, dim=-1)
    return dict(
        mixed_qkv=rnd(tokens, 2 * H * K + HV * V),
        a=a,
        b=b,
        A_log=rnd(HV, dtype=torch.float32, scale=0.5),
        dt_bias=rnd(HV, dtype=torch.float32, scale=0.1),
        state=rnd(slots, HV, V, K, dtype=torch.float32, scale=0.01),
        state_indices=torch.arange(1, slots, dtype=torch.int32, device="cuda").view(
            num_reqs, width
        ),
        cu_seqlens=torch.arange(
            0, tokens + 1, width, dtype=torch.int32, device="cuda"
        ),
        num_accepted_tokens=torch.randint(
            1, width + 1, (num_reqs,), generator=g, device="cuda", dtype=torch.int32
        ),
        output_gate=rnd(tokens, HV, V),
        norm_weight=rnd(V, scale=0.1),
        out=torch.empty(tokens, HV, V, dtype=torch.bfloat16, device="cuda"),
        scale=K**-0.5,
        norm_eps=1e-6,
        output_gate_activation="silu",
    )


def _request(full: dict, r: int, width: int) -> dict:
    rows = slice(r * width, (r + 1) * width)
    one = dict(full)
    for name in ("mixed_qkv", "a", "b", "output_gate"):
        one[name] = full[name][rows]
    one["state"] = full["state"].clone()
    one["state_indices"] = full["state_indices"][r : r + 1].contiguous()
    one["cu_seqlens"] = full["cu_seqlens"][:2].clone()
    one["num_accepted_tokens"] = full["num_accepted_tokens"][r : r + 1].clone()
    one["out"] = torch.empty_like(full["out"][rows])
    return one


@pytest.mark.parametrize("num_reqs", [8, 64])
@pytest.mark.parametrize("H,HV", [(16, 32), (16, 16)])
@torch.inference_mode()
def test_request_alone_matches_its_batch_rows(num_reqs, H, HV):
    from vllm.third_party.flash_linear_attention.ops.fused_gdn_decode_post_conv_mtp import (  # noqa: E501
        fused_gdn_decode_post_conv_mtp_triton,
    )

    width = 8
    full = _inputs(num_reqs, width, H, HV)
    batch = dict(full, state=full["state"].clone())
    fused_gdn_decode_post_conv_mtp_triton(**batch, batch_invariant=True)
    for r in (0, num_reqs // 2, num_reqs - 1):
        one = _request(full, r, width)
        fused_gdn_decode_post_conv_mtp_triton(**one, batch_invariant=True)
        rows = slice(r * width, (r + 1) * width)
        assert torch.equal(one["out"], batch["out"][rows])
        slots = full["state_indices"][r].long()
        assert torch.equal(one["state"][slots], batch["state"][slots])


def test_batch_invariant_mode_selects_the_fixed_tile_port(monkeypatch):
    import functools

    from vllm import envs
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    impl = gdn.fused_mtp_decode_impl()
    assert isinstance(impl, functools.partial)
    assert impl.func is gdn.fused_gdn_decode_post_conv_mtp_triton
    assert impl.keywords == {"batch_invariant": True}
