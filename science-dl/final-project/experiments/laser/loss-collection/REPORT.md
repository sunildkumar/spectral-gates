# Tokenization timing and batched loss collection

## Full search-partition tokenization

Timed the exact existing `answer_tokens` routine over all **13,151 calibration
prompts**, including separate prompt/joint encodes and the decoded-text round-trip
check. The three passes took **1.895, 1.840, and 1.794 seconds**; median
**1.840 seconds**. Each pass produced the same encoded-data hash. There were
208,797 prompt tokens, 13,304 answer tokens, and no boundary fallbacks.

This excludes data/model loading, padding, GPU work, and the encoding hash
calculation. It measures the per-example routine used by the evaluator, rather
than a faster replacement tokenizer interface.

Multiplying the median by 588 candidates gives **1,082 seconds, or 18.0 minutes
of aggregate repeated work**. Caching once per worker could avoid approximately
that work: the existing worker baseline tokenization could serve as its one-time
preparation. At ideal five-worker scaling this corresponds to about **3.6 minutes
of wall time**, not a guaranteed saving. CPU contention, overlap, and cache
preparation/lookup costs can change it. Tokenization caching was measured only,
not implemented.

## Loss-collection change and correctness

Previously, each example's CUDA loss scalar was converted separately to a Python
float. The evaluator now keeps the same per-example CE calls, tensor slices, and
reductions, stacks their scalar outputs, and transfers them to the CPU once per
batch. It does not vectorize or change the CE arithmetic.

Compared against the evaluator from Git commit `d612f01`; the full reference
commit and source hashes are recorded in [config.json](config.json). The benchmark uses
GPU 0 (RTX 4090), batch size 32, FP32/eager attention/TF32 disabled, the first
513 calibration examples, and four repeats for both the unchanged model and
the fixed layer-27 `gate_proj` rank-10 intervention. The 513-example subset tests
a partial final batch and retains three multi-token answers.

All **4,104 paired per-example comparisons were byte-for-byte identical**,
including completions, correctness flags, NLL, and mean NLL. All aggregate
metrics except elapsed time were exactly identical. The 16 timed evaluations
have matching per-configuration row hashes; one canonical output file per
configuration is archived here. Full-model hashes, single-matrix targeting,
frozen parameters, and exact restoration also passed. All 21 CPU checks passed.

## Timing

Each path was warmed on one batch before timing. Old/new order alternates between repeats.
Times include evaluation, tokenization, decoding, and per-example output writing;
SVD and integrity checks are outside these evaluation timings.

| Configuration | Old median | New median | Change in time |
| --- | ---: | ---: | ---: |
| Unchanged model | 8.850 s | 8.660 s | −2.1% |
| Fixed intervention | 8.427 s | 8.560 s | +1.6% |

These end-to-end measurements show **no consistent overall speedup**. Do not use
them to reduce the full-sweep budget estimate.

An isolated diagnostic measured only the CE calls and scalar collection, using
synthetic FP32 logits with the real first 32 calibration examples' sequence/target
shapes and a 151,669-entry vocabulary. After 20 paired warmups, eight groups of
100 repetitions alternated the measurement order. Median time fell from
**2.102 ms to 1.200 ms per collection**, a **1.75× speedup for that stage**.
Every loss value remained exact. This excludes model forward passes, generation,
tokenization, and IO, and uses synthetic logits rather than model outputs; it
does not establish a 1.75× evaluator speedup.

The small change is retained because it demonstrably reduces the isolated
transfer overhead while preserving results exactly. Its effect on full search
runtime remains unestablished. Batch size, tokenization, logits computation,
integrity checks, the search grid, and selection rules remain unchanged.
No test data or full sweep was evaluated.

## Reproduction

Use the environment and bounded command in [the experiment README](../README.md).
The benchmark loads the reference source directly from its recorded Git commit,
requires cached checkpoint files, and fails on any output/metric discrepancy.
The isolated diagnostic can then be rerun from the repository root:

```sh
UV_PROJECT_ENVIRONMENT="$PWD/science-dl/final-project/.venv-laser" \
uv run --project science-dl/final-project --locked --no-default-groups --group laser --no-sync python \
  science-dl/final-project/experiments/laser/loss-collection/isolated_benchmark.py
```

It writes its result to ignored `.build/laser/loss-collection/`; use the same
environment exports, particularly `CUDA_VISIBLE_DEVICES=0` and `HF_HOME`.
