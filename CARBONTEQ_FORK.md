# CarbonTeq vLLM fork

Status: published development release `carbonteq-v0.35.0.post1` for
Posttrain 0.5.0.

The fork carries CarbonTeq's batch-invariance work for SM120 and Qwen3.5 GDN
models, host-side LoRA kernel metadata, session-aware prefix eviction, LFM2
DSpark speculative decoding and an optional SM120 paged-attention backend.
Uno speculative decoding is not carried on this base (Posttrain decision D9):
vLLM v0.35 removed Model Runner V1, which Uno was built on.

## Upstream base

- Repository: `https://github.com/vllm-project/vllm`
- Base: tag `v0.35.0`, commit `4cc0dd4cb95e7cbe783e2532778520cfda95b914`.
  The delta was qualified on `v0.35.0rc2` (`c1652017`); `v0.35.0` adds only
  three CI configuration commits, so the rebased code is byte-identical.
- Expected origin: `git@github.com:carbonteq-ai/vllm.git`
- Release branch: `codex/carbonteq-v0.35.0` (rebased from
  `codex/carbonteq-v0.35-candidate`).
- Published CarbonTeq commit: the commit tagged `carbonteq-v0.35.0.post1`.
- Precompiled binary wheel for direct Git installs: upstream
  `https://wheels.vllm.ai/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm-0.35.0-cp38-abi3-manylinux_2_28_x86_64.whl`,
  SHA-256 `c1d271311e83a8272ef2b596f28f1145599dde26acdcc38046bb306fc762475b`.
- Previous release: `carbonteq-v0.29.1.dev4` (`f09e4479`, upstream base
  `44dd18fe`), recorded under "Previous release" below.
- The base requires torch 2.14.

## Maintained delta

Batch invariance (`VLLM_BATCH_INVARIANT=1`):

- A model-independent hybrid SM120 invariant matmul (`_SM120_HYBRID_RULE`):
  per (N, M) cell, a Triton tile for decode-sized M and cuBLASLt once M x N
  passes about 512k. On SM120 every non-split-K kernel returns the same bits
  (139 Triton tiles and cuBLASLt under the invariant workspace limits matched
  on 94 shapes from 21 models, M 2-8192, with and without bias), so the kernel
  may change with M; M=1 always stays on Triton (cuBLAS GEMV differs). Fitted
  on an RTX PRO 6000 sweep; leave-one-model-out it runs GEMMs 1.16x faster
  than the previous fixed-BLOCK_K rule. It serves every shape upstream's
  measured SM120 table (#57456) misses, and table shapes take cuBLAS where
  the rule picks it.
  That table superseded the fork's own K2-Horizon entries. The fp32 LM head
  uses the same invariant kernel, and fp32 GEMMs with at most 64 rows use a
  16-row tile with an unchanged BLOCK_K.
- Short-conv and Qwen3.5 GDN layers:
  - the Triton GDN prefill;
  - one decode kernel for pure and mixed steps (ReplaySSM when it is enabled,
    otherwise the packed decode kernel);
  - one row per program in the gated RMSNorm;
  - prefill chunks ending on 64-token boundaries;
  - every prefill using the unfused conv path, because v0.35's fused
    `gdn_prefill_conv` runs only in pure-prefill steps and rounds differently
    from the mixed-step path.

  Other GDN families, including Olmo hybrid GDN, which now derives from the
  Qwen layer, refuse invariant mode until validated.
- Qwen3.5 draft verification (DFlash): a step that mixes verify rows with
  prefills sends the verify rows through the same fused MTP kernel and gated
  norm as a verify-only step, and the prefill rows through the prefill-only
  path. The CUDA MTP op splits each value head over 1, 2 or 4 CTAs by request
  count, so batch-invariant mode uses its Triton port with one value tile per
  head.
- Invariant CUDA RMSNorm.
- Qwen3.5's Gemma RMSNorm (`Qwen3_5RMSNorm`, NVIDIA model) uses the model's
  Triton Gemma norm (one program per row, fused residual add) with a fixed warp
  count, instead of FlashInfer's kernels, which change a row's bits with the
  launch's row count. The default Triton launch also switches warps at 384
  rows. The fused kernel is 3.5-7x faster than the unfused native norm.
- Batch-invariant split-KV in the Triton unified attention kernel. KV is cut
  into fixed segments at absolute positions (128 tokens, growing only with
  `max_model_len`), and both kernels fold them in order, so the 2D and
  split-KV kernels return identical bits.
  - Fixed segments run split-KV only for single-token queries, never use the
    sliding-window segment layout, and keep the SM120 16/64 segment switch
    off.
  - The sliding-window V mask is applied during the V load, which lets
    head-512 windowed layers fit SM120 shared memory.

Runtime:

- LoRA kernel metadata (`prepare_tensors`) is built from host indices with
  numpy, which removes a GPU sync per step. The host path copies the token
  mapping before its no-LoRA exit, as upstream #66486 requires.
- Session-aware prefix-cache eviction:
  - `AsyncLLM`/`LLMEngine.release_session` and `POST /v1/sessions/release`
    move a finished session's cached blocks to the front of the free queue.
  - Blocks another live session still holds are left in place.
- LFM2 DSpark speculative decoding:
  - LFM2/LFM2-MoE expose EAGLE-3 auxiliary hidden states.
  - `Lfm2DSparkDraftModel` maps to `Qwen3DSparkModel` in
    `SpeculativeConfig.hf_config_override`, with interleaved RoPE and a
    Markov-fed confidence head.
- Optional `SM120_FA4` attention backend:
  - The kernel ships in the `sm120-paged-attention` package (the `sm120`
    extra), at 0.1.1, commit `a85fbcb` (the `sm120` extra pins it): nvidia-cutlass-dsl 4.8, and head
    size 256 no longer copies the paged KV cache to dense on every call
    (that copy faulted inside the engine on Qwen3.5).
  - Published as tag `v0.1.1`.
  - The backend takes the layer's cache spec in
    `get_supported_kernel_block_sizes`, and under batch invariance decode
    uses the M64N64 tile that mixed varlen steps use.
- Version from CarbonTeq tags.

Upstream backports (not in `v0.35.0`; drop when the base includes them):

- `e634a0db` (#71166), ReplaySSM fp32 precision, as `c8aa60d1`. The conflict
  with post-rc2 ring trackers keeps rc2's ring layout.

Superseded on this base and not carried:

- Multi-turn prefix reuse for hybrid models (`28705a52`), replaced by upstream
  #67053.
- DFlash/DSpark trailing prefix-cache block (`263363e4`). Upstream #54163
  fixed it, and #66234 then removed EAGLE block dropping entirely.
- The fork's K2-Horizon SM120 matmul table, replaced by upstream #57456.
- Uno (dropped with Model Runner V1).

## Compatibility constraints

- Under batch invariance, models with GDN layers end partial prefill chunks on
  64-token boundaries (at most 63 tokens of step budget).
- Invariance holds for batching, prefix-cache hits and multi-turn reuse on
  Qwen3.5 with `TRITON_ATTN` or `SM120_FA4`, with or without DFlash. It does
  not hold for FlashAttention 2 under full CUDA graphs.
- Batch-invariant split-KV scratch grows with `max_model_len`: one segment
  slot per 128 tokens, rounded up to a power of two.
- `SM120_FA4` needs `sm120-paged-attention` and does not support sinks, ALiBi,
  soft cap, FP8 KV or DCP/PCP.
- `CacheConfig.mamba_cache_mode` no longer exists (upstream #63830).
- Offline jobs set `USE_HUB_KERNELS=0`. transformers 5.25 enables Hugging Face
  hub kernels by default.

## Regression tests

Run from the fork root in a vLLM development environment (CPU tests
included):

```bash
pytest -q \
  tests/v1/determinism/test_matmul_batch_invariant.py \
  tests/v1/determinism/test_attention_batch_invariant_segments.py \
  tests/v1/determinism/test_rms_norm_batch_invariant.py \
  tests/v1/determinism/test_rms_norm_cuda_batch_invariant.py \
  tests/v1/determinism/test_qwen3_5_rms_norm_batch_invariant.py \
  tests/v1/determinism/test_gdn_mtp_batch_invariant.py \
  tests/v1/core/test_batch_invariant_prefill_split.py \
  tests/v1/core/test_kv_session_release.py \
  tests/v1/spec_decode/test_lfm2_dspark.py \
  tests/v1/attention/test_sm120_fa4.py
pytest -q --noconftest tests/lora/test_lora_metadata_host.py
pytest -q tests/kernels/attention/test_triton_unified_attention.py -k "not use_td"
python tools/carbonteq/gdn_mixed_step_invariance.py      # prints EQUAL
python tools/carbonteq/batch_invariance_smoke.py TRITON_ATTN
python tools/carbonteq/batch_invariance_smoke.py AUTO
```

Results on an RTX 3070 Ti (SM86, 8 GB), 2026-12-07:

- The focused suites pass: matmul, RMSNorm and LoRA tests 524 passed and 14
  skipped; split-KV segments 34; session, DSpark and FA4 policy tests 16.
- The Triton attention kernel suite passes the 450 tests that fit the card.
  The other 1,206 fail on the card itself, not in the port:
  - 905 use FP8 types SM86 cannot compile;
  - 301 run out of memory on 32k-block caches.
- Batch-invariance smoke on Qwen3.5-0.8B: 8 prompts, run alone, batched and
  batched with prefix hits. Logprobs are bit-exact on `TRITON_ATTN` and on
  the default backend, with CUDA graphs, prefix caching and async scheduling
  on.
- Qwen2.5-0.5B is bit-exact as well.

Results on the RTX PRO 6000 (SM120), 2026-12-07:

- Triton unified attention 1656 passed; split-KV segments 34; invariant matmul
  45; LoRA shrink invariance 18; SM120 FA4 policy 5.
- Mamba/GDN kernels 1404 passed. The 7 failures are Mamba2-only SSD configs
  above SM120's 101 KB shared memory and FlashInfer JIT cases without `nvcc`.
- Real AutomationBench prompts on Qwen3.5-4B (24 episodes, 4.3k-10.6k tokens,
  r16 LoRA, DFlash 7, prefix caching, production sampling): batched,
  prefix-cache-hit and multi-turn outputs are bit-exact (0/24 in tokens and
  logprobs) on `TRITON_ATTN` and `SM120_FA4`. Before the draft-verification
  fix, DFlash batched runs differed in 24/24.
- Rollout throughput (96 real requests, DFlash 7, r16 LoRA served at rank 64,
  batch invariance on): `SM120_FA4` 2,844 tokens/s and `TRITON_ATTN` 2,649
  with the hybrid matmul and fused norm (2,621 and 2,514 with the hybrid
  matmul alone; 2,445 and 2,398 before both). Non-invariant default: 2,560;
  non-invariant `SM120_FA4`: 2,690-2,890. Routing all verify steps through the unfused Triton
  GDN path instead would give 2,408 on `SM120_FA4`.

## Rebase procedure

1. Pick an immutable upstream tag (or record why a commit is used).
2. Replay this delta with `git cherry-pick -x`, and record which changes
   upstream supersedes.
3. Run the regression tests above. Then repeat SM120 qualification on the RTX
   PRO 6000 and the Qwen3.5 batch-invariance smoke at c1-c32.
4. Push the fork commit and tag before advancing any Posttrain pin or
   lockfile.

## Stable-promotion gates

- Branch, tag and `sm120-paged-attention` 0.1.1 are published.
- SM120 qualification (see above).
- Posttrain image build and a Qwen3.5 rollout smoke with the TRL fork
  candidate.

## Previous release (carbonteq-v0.29.1.dev4)

The record below describes the dev4 release on upstream `44dd18fe`. It is
kept for history; its Uno sections do not apply to this base.

Status: published development release.

This branch carries CarbonTeq's native Uno Psi-Spec integration and optional
SM120 paged-attention backend. Posttrain may select this candidate for the
qualified inference and native-LoRA Uno profiles described below. Full-weight
and QLoRA Uno updates remain unsupported and must fail during Posttrain job
compilation.

### Upstream base

- Repository: `https://github.com/vllm-project/vllm`
- Commit: `44dd18fe0bb0f13157f97a5aa029b6604468fca6`
- Expected origin: `git@github.com:carbonteq-ai/vllm.git`
- Expected upstream: `https://github.com/vllm-project/vllm.git`
- Development branch: `codex/sm120-attention-platform`
- Published CarbonTeq functional commit:
  `e1b009d3d43fa631524968241390155590f90d0a`

### Maintained delta

- `SpeculativeConfig(method="uno")` with a separately pinned adapter identity,
  noise policy, and vocabulary bound.
- One native `UnoProposer` sharing the target model and KV cache rather than
  allocating a second causal model.
- Position-gated LoRA application: the Uno adapter is active only on future
  noise rows; vLLM's target sampler, verifier, and logprob path remain
  authoritative.
- One complete eight-candidate Uno block: the clean target-policy root remains
  at candidate position zero followed by seven future Uno drafts. vLLM verifies
  the block in one target pass and may emit one correction token, for at most
  nine scheduler outputs per step.
- Native policy-LoRA composition: target and seed rows select the request
  policy adapter, while noise rows select an atomically refreshed
  policy-plus-Uno composite adapter.
- Compact proposal inputs containing the target-sampled seed plus noise rows.
- Eager Uno proposal forwards while target execution uses ordinary vLLM full
  decode graphs. Proposer replay is deliberately unavailable because it has
  not passed proposal/logprob equivalence under batch churn.
- An opt-in SM120 paged-KV attention backend extracted behind vLLM's attention
  contract. Target-model graph support is part of the backend capability;
  there is no environment-variable gate or silent backend substitution.
  The optional `sm120` extra selects `sm120-paged-attention` 0.1.0 at immutable
  commit `99a6fe0acbb4756735aa8e47236f8b74e3f7c4be`; its release wheel SHA-256 is
  `3149a539c3296afbc56dfec88e86012fa00c8ac167eb828fa95efe90fdd38430`.
- A deterministic SM120 prefill policy that freezes the qualified M64N64
  reduction tile. The direct fixed-Q/K/V oracle is bit-exact across c1-c8;
  full-model batch invariance still requires vLLM's invariant linear path.
- A dedicated SM120 invariant-matmul config family measured against K2's real
  transposed-weight layout. It keeps fixed K-reduction tiles, tuned c4-c32
  decode/proposal buckets, and the proven large-prefill configuration.
- A model-independent SM120 invariant-matmul rule (`_SM120_GENERIC_RULE`):
  60 cells keyed by output width N and row count M with BLOCK_K fixed at 64, so
  the reduction order never changes. It serves every shape the K2 table misses.
  The fp32 LM head (`head_dtype=float32`) goes through the same invariant
  kernel instead of cuBLAS.
- Batch invariance for hybrid layers: the short-conv backend declares support,
  and Qwen3.5 GDN layers use the Triton prefill, one decode kernel for pure and
  mixed steps, and one row per program in the gated RMSNorm. Other GDN
  families refuse invariant mode until validated.
- Batch-invariant split-KV in the Triton unified attention kernel: KV is cut
  into fixed segments at absolute positions (128 tokens, growing only with
  `max_model_len`) and folded in order, so the split and single-pass kernels
  return identical bits and the backend still picks between them by batch
  size. The sliding-window V mask moved into the V load, which lets head-512
  windowed layers fit SM120 shared memory.
- Invariant RMSNorm without a residual uses vLLM's CUDA kernel, whose block
  size is pinned under VLLM_BATCH_INVARIANT, whenever every row starts 16-byte
  aligned (so its scalar/vector read split, and reduction order, cannot vary);
  other layouts keep the Triton kernel. Strided q/k/v views are no longer
  copied first.

- LFM2 DSpark (candidate, `codex/lfm2-dspark`): `Lfm2ForCausalLM` implements the
  EAGLE-3 auxiliary hidden-state interface (embedding and each layer's output,
  `hidden + residual`), `Lfm2DSparkDraftModel` maps to `Qwen3DSparkModel` with
  its interleaved RoPE (`rope_is_neox_style`) and Markov-fed confidence head
  (SGLang's `markov_rank > 0` default), and LFM2/LFM2-MoE size their
  short-conv page padding with the speculative tokens, which the runtime
  `ShortConv` state already includes. Ported from SGLang #31041; the short-conv
  verify rollback it adds is covered by vLLM #50272 in this base. Evidence on the
  RTX PRO 6000 with `LiquidAI/LFM2.5-2.6B@654f9463` and
  `LiquidAI/LFM2.5-2.6B-DSpark@458cedab`, nine speculative tokens, greedy,
  256 output tokens (`tools/carbonteq/lfm2_dspark_check.py`): with
  `VLLM_BATCH_INVARIANT=1` DSpark output equals target-only output for all
  nine sequences, 2.31x at concurrency 1 and 2.11x at 32; without invariance
  2.10x and 1.27x; 2.24-2.34 of nine draft tokens accepted per step.

### Compatibility constraints

- Tensor parallel size 1 and pipeline parallel size 1.
- Full-weight targets require at least two LoRA slots for fixed Uno plus startup
  profiling. Policy-LoRA targets require three slots and a supported rank at
  least as large as policy rank plus Uno rank.
- The target model vocabulary upper bound must be provided as
  `uno_mask_token_id`.
- Under batch invariance, models with GDN layers end partial prefill chunks
  on 64-token boundaries (FLA_CHUNK_SIZE), costing at most 63 tokens of step
  budget; the GDN chunk kernel is bit-exact only across aligned splits.
  Prefix caching with GDN is not yet validated under invariance (the fork
  warns at startup).
- The clean root must not be emitted separately. Removing it from the verified
  block breaks autoregressive alignment and collapsed measured acceptance.
- Uno has no benchmark-only deterministic-noise or CUDA-graph switches. The
  production path uses stochastic uniform noise and an eager proposer.

### Regression tests

Run from the fork root in a complete vLLM development environment:

```bash
pytest -q \
  tests/config/test_uno_speculative_config.py \
  tests/v1/attention/test_sm120_fa4.py \
  tests/v1/spec_decode/test_uno.py \
  tests/v1/spec_decode/test_lfm2_dspark.py \
  tests/lora/test_layers.py \
  tests/lora/test_lora_manager.py
ruff check \
  vllm/config/speculative.py \
  vllm/config/vllm.py \
  vllm/lora \
  vllm/v1/attention/backends/sm120_fa4.py \
  vllm/v1/spec_decode/uno.py \
  tests/config/test_uno_speculative_config.py \
  tests/v1/attention/test_sm120_fa4.py \
  tests/v1/spec_decode/test_uno.py
```

Batch-invariance changes are covered by:

```bash
pytest -q \
  tests/v1/determinism/test_matmul_batch_invariant.py \
  tests/v1/determinism/test_attention_batch_invariant_segments.py \
  tests/v1/core/test_batch_invariant_prefill_split.py \
  tests/v1/determinism/test_rms_norm_cuda_batch_invariant.py \
  tests/kernels/attention/test_triton_unified_attention.py -k "not use_td"
```

On the RTX PRO 6000 these pass 45, 34 and 1,588 tests. End-to-end with
`VLLM_BATCH_INVARIANT=1`, logprobs are bit-exact at c1-c32 on K2-Horizon-7B,
LFM2.5-2.6B, Gemma-4-12B, Gemma-4-E4B, Qwen2.5-0.5B and Qwen3.5-2B/27B, and
across staggered arrivals on K2, LFM, both Gemma models and Qwen3.5-2B (with
chunked prefill on). At c4 the fork
runs 2.1-3.4x faster than the upstream invariant configuration (Gemma-4-12B
87 -> 215 tok/s, LFM2.5-2.6B 250 -> 850 tok/s).

The retained RTX PRO environment passes the focused mapping tests and the
native GPU smokes recorded in the Posttrain consumer documentation. A real K2
rank-8 policy-LoRA optimizer step also passed across policy versions `0` and
`1`, with 32/32 finite target logprobs and maximum post-update logprob movement
`0.0655067` while completion tokens stayed stable.

The deterministic SM120 prefill policy also passes its focused CPU policy test
and an RTX PRO kernel oracle. The strict end-to-end checkpoint matched all
responses at c8, c16, and c32. Its original c4 mean was 270.45 output tok/s
versus 526.41 for the numerically unstable fast candidate; this localized the
remaining cost to invariant model linears.

The shape-tuned invariant-linear path supersedes that 270.45 tok/s checkpoint:
two matched c4 runs averaged 445.36 output tok/s, while two-repeat diagnostics
matched c8 8/8, c16 16/16, and c32 32/32 responses. The focused invariant
matmul suite passes 35 tests on SM120.

The release-clean production configuration removes the rejected prefix path,
proposer graph code, benchmark-only deterministic noise, and SM120 graph/debug
environment switches. With released `sm120-paged-attention` 0.1.0 it reached
435.78 output tok/s on the matched warm c4 5K-prompt/1K-output control, with
zero preemptions.

### Rebase procedure

1. Rebase this branch onto an explicitly selected immutable upstream commit.
2. Resolve speculative-config and GPU-runner seams without weakening the
   complete-block verification contract.
3. Run the focused suite, vLLM's relevant speculative/LoRA suites, and lint.
4. Repeat native target-logprob, tool-call, mixed-concurrency, lifecycle, and
   optimizer-update qualification on the RTX PRO.
5. Push the fork commit before advancing any Posttrain pin or lockfile.

### Qualified release boundary

- Native inference and native rank-8 policy-LoRA refresh are qualified.
- Full-weight Uno refresh is not qualified and is not part of this release.
- QLoRA Uno refresh is not qualified and is not part of this release.

### Stable-promotion gates

- Distributional equivalence against ordinary vLLM.
- Abort/drain and mixed-batch churn.
- Matched warm long-prompt throughput comparison.
- Complete block-width-eight oracle against ordinary vLLM, including
  output-budget/EOS boundaries and policy-LoRA refresh.
- Full-weight and QLoRA refresh require independent designs, live optimizer
  gates, and a later release before Posttrain may admit them.
