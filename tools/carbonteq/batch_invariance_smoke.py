# SPDX-License-Identifier: Apache-2.0
"""Batch-invariance smoke test (default model Qwen3.5-0.8B).

Usage: python tools/carbonteq/batch_invariance_smoke.py [TRITON_ATTN|AUTO]
Optional env: MODEL, MAXTOK, EAGER=1, NOPC=1, NOCHUNK=1, NOASYNC=1.

Each prompt runs alone, then all prompts run together. Greedy token ids and
their logprobs must be bit-identical. Prints a JSON summary.
"""

import json
import os
import sys

os.environ.setdefault("VLLM_BATCH_INVARIANT", "1")
os.environ.setdefault("USE_HUB_KERNELS", "0")

from vllm import LLM, SamplingParams  # noqa: E402

PROMPTS = [
    "Write a short poem about the sea.",
    "Explain how a hash map works in two sentences.",
    "List three prime numbers greater than 100.",
    "Translate 'good morning' into French, Spanish and German.",
    "What is the capital of Australia? Answer briefly.",
    "Describe the water cycle for a ten-year-old.",
    "Give a one-line Python function that reverses a string.",
    "Summarize the plot of a heist movie in three sentences."
    + " Make it original." * 40,  # long prompt: several KV segments
]


def run(llm, prompts, params):
    outs = llm.generate(prompts, params, use_tqdm=False)
    result = []
    for o in outs:
        c = o.outputs[0]
        lps = [next(iter(d.values())).logprob for d in c.logprobs]
        result.append({"ids": list(c.token_ids), "lps": lps})
    return result


def main():
    backend = sys.argv[1] if len(sys.argv) > 1 else "TRITON_ATTN"
    llm = LLM(
        model=os.environ.get("MODEL", "Qwen/Qwen3.5-0.8B"),
        max_model_len=4096,
        gpu_memory_utilization=0.6,
        enable_prefix_caching=os.environ.get("NOPC") != "1",
        enforce_eager=os.environ.get("EAGER") == "1",
        enable_chunked_prefill=os.environ.get("NOCHUNK") != "1",
        max_num_seqs=32,
        async_scheduling=os.environ.get("NOASYNC") != "1",
        **({} if backend == "AUTO" else {"attention_config": {"backend": backend}}),
        seed=0,
    )
    params = SamplingParams(
        temperature=0.0, max_tokens=int(os.environ.get("MAXTOK", "96")), logprobs=0
    )
    alone = [run(llm, [p], params)[0] for p in PROMPTS]
    llm.reset_prefix_cache()
    together = run(llm, PROMPTS, params)
    # Repeat together with prefix-cache hits from the previous batch.
    cached = run(llm, PROMPTS, params)
    mismatches = []
    for i, (a, t, c) in enumerate(zip(alone, together, cached)):
        for name, other in (("batched", t), ("cached", c)):
            if a["ids"] != other["ids"] or a["lps"] != other["lps"]:
                first = next(
                    (
                        k
                        for k, (x, y) in enumerate(zip(a["lps"], other["lps"]))
                        if x != y
                    ),
                    None,
                )
                d = (
                    None
                    if first is None
                    else abs(a["lps"][first] - other["lps"][first])
                )
                mismatches.append(  # noqa
                    {
                        "prompt": i,
                        "vs": name,
                        "first_diff": first,
                        "delta": d,
                        "a0": a["lps"][:2],
                        "b0": other["lps"][:2],
                    }
                )
    print(
        json.dumps(
            {
                "backend": backend,
                "env": {k: os.environ.get(k) for k in ("EAGER", "NOPC", "NOCHUNK")},
                "prompts": len(PROMPTS),
                "tokens": sum(len(a["ids"]) for a in alone),
                "mismatches": mismatches,
            }
        )
    )


if __name__ == "__main__":
    main()
