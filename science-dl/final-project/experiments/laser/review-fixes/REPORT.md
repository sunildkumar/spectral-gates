# Batch-128 memory fix, test-selection guard, and search cost

## Changes

The 512-example batch-size benchmark missed a longer calibration prompt.
Its largest prompt-plus-answer sequence was 64 tokens, whereas the full
13,151-example calibration partition contains a 171-token sequence at processed
index 4594. Evaluating batches covering indices `[4352, 4608)` with the old
evaluator reproduced CUDA OOM on the 24 GB RTX 4090, requesting a 12.39 GiB
logits allocation.

Two memory-lifetime changes retain batch size 128:

- The teacher-forced full-sequence loss pass sets `use_cache=False`; it never
  consumes that pass's KV cache. Autoregressive generation keeps its KV cache.
- Full vocabulary logits and the collected loss tensors are released after
  transferring losses, before another batch's model call.

All vocabulary positions and per-example CE kernels/reductions remain unchanged.
No smaller batches, precision changes, sorting, filtering, or rank-grid changes
are introduced.

Test mode now rejects a selection explicitly marked `full_calibration: false`
before data/model loading, CUDA checks, or output-directory creation. Complete
legacy sweep selections without this newer field remain compatible.

## Validation on GPU 0

Runtime: pinned Qwen3-0.6B Base, PyTorch 2.8.0+cu126, Transformers 4.57.6,
FP32, eager attention, TF32 disabled, seed 0. Only GPU 0 (RTX 4090) was visible.
See [config.json](config.json) for revision, source/data hashes, software, and
every batch's maximum joint-token length.

The benchmark:

1. Compared old/new evaluations at batch 128 on the first 513 calibration
   prompts, including a partial final batch and multi-token answers.
2. Reproduced the old evaluator's OOM in the two longest calibration batches.
3. Evaluated the **entire 13,151-example calibration partition** with the fixed
   evaluator for the unchanged model and one fixed layer-27 `gate_proj`,
   retaining 1% rank.
4. Compared old/new outputs for that same fixed intervention on the 513-example
   subset, and exercised the longest batches with 90% rank on all three
   layer-27 MLP projections.

Both comparisons were **byte-for-byte identical**, including completions,
correctness, per-example losses, and all non-timing aggregate metrics:
1,026 paired example comparisons. Every intervention passed single-matrix
targeting, SVD reconstruction, frozen-parameter, and exact-restoration checks.
All 22 CPU checks passed, including the new partial-selection regression.
An actual archived smoke selection was also rejected with CUDA hidden and an
unused data path, without creating an output directory.

| Evaluation | Peak allocated | Peak reserved |
| --- | ---: | ---: |
| Old unchanged model, first 513 | 13.01 GiB | 18.00 GiB |
| Fixed unchanged model, first 513 | 6.92 GiB | 11.68 GiB |
| Fixed unchanged model, full calibration | 14.73 GiB | 17.19 GiB |
| Fixed gate rank-10 intervention, full calibration | 14.76 GiB | 17.41 GiB |
| Fixed longest-batch checks, maximum across projections | 14.76 GiB | 22.01 GiB |

Reserved memory includes reusable allocator cache. The cold longest-batch stress
check leaves less unreserved headroom than the full ordered passes; these
measurements demonstrate a completed run, not a universal four-GiB reserve.

The actual subprocess launcher's bounded validation is recorded separately in
`launcher-check.json`: it uses the first 4,608 calibration prompts, including the
previously failing region, and one rank on each of the three late-layer MLP
projections. Its per-example outputs remain in ignored
`.build/laser/review-fixes-launcher/`.

## Updated full-search estimate

These estimates use the current **588 interventions**, plus the unchanged
baseline, with 84 matrices and seven retained fractions per matrix. The earlier
12.83-hour estimate concerned 392 interventions and a 512-example extrapolation.

Measured on one RTX 4090 over the entire ordered calibration partition:

| Component | Measured time |
| --- | ---: |
| Unchanged-model evaluation | 92.38 s |
| Fixed rank-10 intervention evaluation | 91.56 s |
| Per-intervention editing and integrity checks | 13.07 s |
| Combined per-intervention cost | 104.63 s |
| SVD per matrix, conservative maximum of measured projections | 0.158 s |
| Per-worker loading, initial hashes, baseline, and baseline hashes | 107.98 s |

For each worker, estimate:

`107.98 + matrices_assigned × (0.158 + 7 × 104.63)` seconds.

| RTX 4090s | Matrices per worker | Estimated wall time | Allocated GPU-hours |
| --- | --- | ---: | ---: |
| 1 | 84 | **17.1 h** | 17.1 |
| 2 | 42, 42 | **8.6 h** | 17.2 |
| 5 | 17, 17, 17, 17, 16 | **3.5 h** | 17.4 |

The full-precision calculations are in [summary.json](summary.json). Wall time
uses the slowest assigned worker; allocated GPU-hours assume all cards remain
allocated until it finishes. The five-worker estimate includes the unequal
17/16-matrix allocation and each worker's repeated baseline.

Only one GPU was measured. Multi-GPU estimates assume independent workers
achieve the same throughput without CPU, memory-bandwidth, or storage contention.
Other layers/ranks can produce different generation lengths and runtimes.
Parent download/preparation, final result collection, extra parallel startup
costs, and final held-out testing are excluded. These are planning estimates,
not measured two/five-GPU runtimes or guaranteed bounds.

No full rank search or test examples were evaluated. Full-calibration raw
generations remain under ignored `.build/laser/review-fixes/`; this archive
includes metrics/hashes, canonical parity outputs, and longest-batch outputs.

## Reproduction

Use the command and environment in [the experiment README](../README.md).
The reference evaluator is loaded from Git commit `d6c154e`; model files must
already be cached. The benchmark deliberately records and recovers from the old
allocation failure before validating the fixed evaluator.
