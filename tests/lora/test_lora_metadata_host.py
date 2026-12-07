# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CarbonTeq: LoRA kernel metadata built from host-side indices.

The host path must produce exactly the metadata of the device path and must
not synchronize the device (it runs every engine step, and a sync blocks
async scheduling from overlapping the next step)."""

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.lora.ops.triton_ops.lora_kernel_metadata import LoRAKernelMeta
from vllm.lora.punica_wrapper.utils import convert_mapping

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FIELDS = (
    "token_lora_mapping",
    "token_indices_sorted_by_lora_ids",
    "active_lora_ids",
    "num_tokens_per_lora",
    "lora_token_start_loc",
    "no_lora_flag_cpu",
    "num_active_loras_cpu",
)


def _mappings():
    rng = random.Random(7)
    yield []  # empty
    yield [-1] * 37  # no LoRA
    yield [0] * 960  # one adapter, a large decode batch
    for _ in range(20):
        n = rng.randint(1, 3000)
        yield [rng.choice([-1, 0, 1, 2]) for _ in range(n)]


@pytest.mark.parametrize("captured", [None, [1, 2, 4]])
def test_host_metadata_equals_device_metadata(captured):
    for values in _mappings():
        kwargs = dict(max_loras=3, max_num_tokens=4096, device=DEVICE)
        if captured:
            kwargs["captured_lora_counts"] = captured
        device_meta = LoRAKernelMeta.make(**kwargs)
        host_meta = LoRAKernelMeta.make(**kwargs)
        mapping = torch.tensor(values, dtype=torch.long, device=DEVICE)
        device_meta.prepare_tensors(mapping)
        host_meta.prepare_tensors(mapping, np.asarray(values, dtype=np.int64))
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        n = len(values)
        for name in FIELDS:
            a, b = getattr(device_meta, name), getattr(host_meta, name)
            if name in ("token_lora_mapping", "token_indices_sorted_by_lora_ids"):
                if bool(device_meta.no_lora_flag_cpu[0]):
                    continue  # never written on the no-LoRA path
                a, b = a[:n], b[:n]
            assert torch.equal(a.cpu(), b.cpu()), (name, values[:20])


@pytest.mark.skipif(DEVICE != "cuda", reason="needs CUDA sync debug mode")
def test_host_metadata_does_not_synchronize():
    meta = LoRAKernelMeta.make(max_loras=1, max_num_tokens=4096, device=DEVICE)
    values = [0] * 900 + [-1] * 60
    mapping = torch.tensor(values, dtype=torch.long, device=DEVICE)
    host = np.asarray(values, dtype=np.int64)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        meta.prepare_tensors(mapping, host)
    finally:
        torch.cuda.set_sync_debug_mode("default")


def _reference_convert(mapping, lora_index_to_id):
    """The per-token loop convert_mapping had before vectorization."""
    lora_id_to_index = {
        lora_id: index
        for index, lora_id in enumerate(lora_index_to_id)
        if lora_id is not None
    }
    index_mapping = list(mapping.index_mapping)
    prompt = [lora_id_to_index[x] if x > 0 else -1 for x in mapping.prompt_mapping]
    lora = [lora_id_to_index[x] if x > 0 else -1 for x in index_mapping]
    embedding = [lora_id_to_index[x] if x > 0 else 0 for x in index_mapping]
    return lora, prompt, embedding


def test_convert_mapping_matches_loop_and_exports_host_indices():
    rng = random.Random(3)
    lora_index_to_id = [None, 11, 5, None]
    for _ in range(30):
        n = rng.randint(0, 500)
        index_mapping = [rng.choice([0, 11, 5]) for _ in range(n)]
        prompt_mapping = [rng.choice([0, 11, 5]) for _ in range(rng.randint(0, 40))]
        mapping = SimpleNamespace(
            index_mapping=tuple(index_mapping), prompt_mapping=tuple(prompt_mapping)
        )
        host: dict = {}
        base, sampler, _, embeddings, lens = convert_mapping(
            mapping, lora_index_to_id, 4, 100, torch.device(DEVICE), host=host
        )
        lora, prompt, embedding = _reference_convert(mapping, lora_index_to_id)
        assert base.cpu().tolist() == lora
        assert sampler.cpu().tolist() == prompt
        assert embeddings.cpu().tolist() == [e * 100 for e in embedding]
        assert host["token_lora_indices"].tolist() == lora
        assert host["sampler_indices"].tolist() == prompt
        assert lens[0] == n and lens[1] == len(prompt_mapping)


def test_convert_mapping_rejects_unknown_lora_id():
    mapping = SimpleNamespace(index_mapping=(1, 99), prompt_mapping=(1,))
    with pytest.raises(KeyError):
        convert_mapping(mapping, [1], 1, 10, torch.device(DEVICE))
