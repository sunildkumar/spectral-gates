# Does gate training preserve the intended computation?

The runner must change only spectral gates and produce the same optimization
trajectory regardless of microbatch partitioning or interruption. These checks
test that behavior, not whether training improves factual accuracy.

## Expected behavior

For a full reduced SVD, `W = U diag(s) Vh`. Setting every gate to one should
recover the original projection and model outputs, up to floating-point error.
This is a reconstruction check before training; gates initialized below one are
not expected to reproduce the base model.

A sum of answer-token losses divided by the total answer-token count should give
the same gradient whether computed as one batch or accumulated microbatches.
Restoring factors, optimizer, scheduler, RNG and data position should reproduce
uninterrupted training.

## Method

The October 25, 2026 GPU check used Qwen3-0.6B-Base revision
`da87bfb608c14b7cf20ba1ce41287e8de496c0cd`, FP32 `gesvd`, eager attention,
disabled TF32 and deterministic algorithms on physical GPU 1 (RTX 4090).
Runtime: PyTorch 2.14.1+cu126, Transformers 5.20.2, Accelerate 1.11.0.

The passing fixture selected zero-based layer 0 `gate_proj`. Independent gates
started at 0.8; the cutoff started at `0.6*(rank+1)` with temperature 2.
Initialization/training/shuffle seeds were 11/13/17. Adam used learning rate
0.001 and a constant scheduler, with microbatch 1 and accumulation 4.

Each formulation used four continuous updates, two interrupted plus two resumed
updates, and one accumulated versus one batch-of-four update: **20 updates total**.
The run used 16 diagnostic examples from the shared CounterFact manifest and
16 validation-example forward passes. No test examples or generation metrics
were evaluated. CPU fixtures separately test unequal answer lengths, partial
windows, epoch boundaries, changing schedules and validation-selection state.

Reconstruction requires relative weight error ≤ `1e-5` and elementwise projection
and valid-logit error ≤ `1e-4 + 1e-4*abs(reference)`. Padding-query logits remain
reported but are excluded from acceptance for masked objectives. Other comparisons
use `1e-5 + 1e-4*abs(reference)`.

## Results

Both formulations passed all layer-0 reconstruction and training comparisons.
The largest valid-logit reconstruction difference was **8.91685e-5**.
Frozen weights and factors remained bitwise unchanged; resumed data order matched.

| Comparison | Independent max absolute difference | Cutoff max absolute difference |
| --- | ---: | ---: |
| Checkpoint reload logits | 0 | 0 |
| Resumed gate parameters | 0 | 0 |
| Resumed gradients | 0 | 0 |
| Accumulated versus unsplit gate parameters | 1.19209e-7 | 0 |
| Accumulated versus unsplit gradients | 3.93018e-7 | 4.76837e-7 |

The run took **112.28 seconds**, including SVD, diagnostics and checkpoint IO.
Peak VRAM was **2.77 GiB allocated / 2.85 GiB reserved**. Continuous-run throughput
at step 4 was **1.20 examples/s** for independent gates and **2.86 examples/s** for
cutoff gates. These short runs include substantial diagnostic overhead.

The CPU suite passes **197 tests and 11 subtests**, including unequal-length
answer normalization, partial accumulation windows, resume across epoch
boundaries, and validation selection. Regression tests also confirm that
completed checkpoints are rejected before an update and that linear/cosine
learning-rate logs match the rates actually used.

### Where reconstruction failed

An earlier layer-27 `gate_proj` check failed before training: weight reconstruction
passed (relative error **5.44e-6**), but valid logits differed by up to
**1.50e-3**, failing the elementwise criterion even on ordinary unpadded input.

A follow-up on one ordinary example compared the original projection, its dense
SVD reconstruction, and the factorized forward:

| Logit comparison | Max absolute difference | Elementwise criterion |
| --- | ---: | --- |
| Original repeated | 0 | Pass |
| Factorized versus original | 1.40762e-3 | Fail |
| Dense SVD versus original | 1.48964e-3 | Fail |
| Factorized versus dense SVD | 1.99318e-4 | Pass |

Dense reconstruction also fails against the original, so this discrepancy exists
without Trainer or the factorized forward. The result is consistent with FP32
reconstruction error propagating through the model; it does not isolate every
numerical cause. Layer 0 was subsequently used as the runner fixture. Its pass
does **not** establish fidelity at layer 27 or the layer-26 `down_proj` research
target. Thresholds were not relaxed.

## Reproduction and evidence

From `science-dl/final-project`, set `HF_HOME` to the pinned-model cache,
`COUNTERFACT_PATH` to the original CounterFact JSON and `VERIFY_OUTPUT` to a new
ignored directory. This command requires a separately allocated GPU 1:

```sh
CUDA_VISIBLE_DEVICES=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  timeout --signal=TERM 1796 \
  uv run --locked python experiments/gates/verify_training.py --layer 0 \
    --gpu-seconds 1796 \
    --manifest experiments/gates/data/counterfact-split-v1.json \
    --dataset "$COUNTERFACT_PATH" --output "$VERIFY_OUTPUT"
```

The script stops at the first failure, 20 update attempts or its time cap.
The two preceding checks used 3.94 seconds and no updates, for about
116.22 seconds total GPU time. No additional GPU run accompanies the later
CPU-tested fixes for completed-resume rejection and learning-rate logging.
The recorded GPU run used the executable sources at
`bce189b928889fba4a6312267456117ce54d9b3a`; its hashes remain in the raw report.

- Passing layer 0: [report](layer0-report.json), [budget](layer0-budget.json),
  [console](layer0-console.txt); W&B run `qwen-gate-training/gu6rk4hx`.
- Initial layer 27: [report](report.json), [runtime/source context](context.json),
  [console](console.txt); W&B run `qwen-gate-training/1vdas21s`.
- Layer-27 dense/factorized comparison: [report](merged-main-diagnostic.json).

The reports preserve settings, manifests, source hashes and discrepancies.
In the layer-0 report, each `*_stage` value refers to a record in `stages`;
duplicate copies of those records have been removed without dropping measurements.
The original generated layout is also available in commit
`b8ad81f73f7539d2efefb28aef97ff9e3ddf7a3f`.
Validation here checks a loss-only hook; CPU fixtures check selection using
synthetic metrics. Generation evaluation and recovery experiments are separate
tests. These results support the runner's mechanics on the tested fixture, not
task improvement or fidelity across arbitrary matrices.
