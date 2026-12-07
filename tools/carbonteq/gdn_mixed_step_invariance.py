# SPDX-License-Identifier: Apache-2.0
"""Is a prompt's prefill bit-identical when it shares a step with decodes?

Usage: VLLM_BATCH_INVARIANT=1 python tools/carbonteq/gdn_mixed_step_invariance.py
(MODEL=... to change the model; prints EQUAL or DIFFERENT).

In-process engine. B alone vs B added while A is decoding (mixed step).
"""

import os

os.environ.setdefault("VLLM_BATCH_INVARIANT", "1")
os.environ.setdefault("USE_HUB_KERNELS", "0")
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

from vllm import SamplingParams  # noqa: E402
from vllm.engine.arg_utils import EngineArgs  # noqa: E402
from vllm.v1.engine.llm_engine import LLMEngine  # noqa: E402

A = "Write a short poem about the sea."
B = "Explain how a hash map works in two sentences."


def first_lp(outs, rid):
    for o in outs:
        if o.request_id == rid and o.outputs and o.outputs[0].logprobs:
            lp = o.outputs[0].logprobs[0]
            return o.outputs[0].token_ids[0], next(iter(lp.values())).logprob
    return None


def run(engine, schedule):
    """schedule: list of (step_index, request_id, prompt)."""
    params = SamplingParams(temperature=0.0, max_tokens=8, logprobs=0)
    got = {}
    step = 0
    pending = list(schedule)
    while True:
        for s, rid, p in [x for x in pending if x[0] == step]:
            engine.add_request(rid, {"prompt": p}, params)
            pending.remove((s, rid, p))
        outs = engine.step()
        for _, rid, _ in schedule:
            if rid not in got:
                r = first_lp(outs, rid)
                if r is not None:
                    got[rid] = (step, r)
        step += 1
        if not pending and not engine.has_unfinished_requests():
            return got


def main():
    args = EngineArgs(
        model=os.environ.get("MODEL", "Qwen/Qwen3.5-0.8B"),
        max_model_len=4096,
        gpu_memory_utilization=0.6,
        enable_prefix_caching=False,
        enforce_eager=True,
        max_num_seqs=32,
        async_scheduling=False,
        seed=0,
    )
    engine = LLMEngine.from_engine_args(args)
    alone = run(engine, [(0, "b0", B)])
    mixed = run(engine, [(0, "a1", A), (2, "b1", B)])
    print("B alone :", alone["b0"])
    print("B mixed :", mixed["b1"], "(A first:", mixed["a1"], ")")
    print("EQUAL" if alone["b0"][1] == mixed["b1"][1] else "DIFFERENT")


if __name__ == "__main__":
    main()
