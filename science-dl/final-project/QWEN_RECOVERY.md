# Controlled spectral recovery inside Qwen

The [experiment report](experiments/gates/recovery-ticket010/README.md) contains
measured results and raw evidence. Reconstruction is checked against a bounded
numerical allowance calibrated on fitting inputs; recovery is checked against
same-basis teachers using separate fitting/check inputs.

`qwen_recovery.py` tests whether gates in a frozen Qwen projection can recover
reachable teacher behavior on a small fixed plain-text sample. It uses saved
spectral factors, document-separated fitting/check inputs and both projection
and full-model output matching. This is a machinery and optimization diagnostic;
it does not measure task learning, generalization to a benchmark, or whether
FineWeb matches Qwen's undisclosed pretraining mixture.

The implementation is based on `main`, which now includes the ticket 008 runner
and ticket 009 evaluator. The [integration verification](experiments/gates/recovery-ticket010/rebase-verification.md)
records the checked base and scope. Earlier GPU evidence used ticket 008 commit
`b8ad81f73f7539d2efefb28aef97ff9e3ddf7a3f`; its provenance remains historical.
Model patching, factor validation,
spectrum scaling and gate checkpoints belong to `qwen_gates.py`. Objectives,
optimizer, normalization across accumulated microbatches, logging and resume
checkpoints belong to `gate_training.py`. Recovery adds teacher construction,
bounded cache IO, document manifests and numerical diagnostics.

## Fixed data and protocol

The [sample manifest](experiments/gates/data/fineweb-recovery-v1.json) records
40 distinct source documents from `HuggingFaceFW/fineweb` revision
`9bb295ddab0e05d785b879661af7260fed5140fc`, shard
`sample/10BT/000_00000.parquet`. The procedure takes the first distinct nonempty
documents in the shard prefix, inspecting at most 256 rows; it is a convenience
sample, not a uniform corpus sample. Acquisition stops before a read would exceed
1 GiB of response bodies and rejects servers that ignore byte ranges.

The prepared sample inspected 40 rows and transferred 5,957,620 bytes. Split seed
7 assigns 32 documents to fitting and 8 to check **before tokenization**. Source
row numbers, dataset IDs, text SHA256s and exact assignments are persisted.
Each document contributes one prefix of at most 64 tokens, with no special
tokens, instructions or chat template. All 40 prepared prefixes have 64 tokens:
2,048 fitting and 512 check tokens.

Raw documents and token IDs remain outside Git. `tokens.json` binds the manifest
and exact token rows with SHA256s. The run loader re-tokenizes persisted source
text using the cached immutable Qwen tokenizer and rejects disagreement.
Neither split assignments nor tokenization depends on training seeds.
The prepared token rows have SHA256
`62447a80b4b913a2fefeb580f00f752659035dc6eb8f0d410e9b9090d894b6e2`.

The target is zero-based layer 0 `gate_proj` in
`Qwen/Qwen3-0.6B-Base@da87bfb608c14b7cf20ba1ce41287e8de496c0cd`.
The pretrained CLI requires a saved 006 gate checkpoint selecting only that
projection, with the original spectrum. It validates the checkpoint, extracts
its factor artifacts and reuses them without another SVD. One model is reused
sequentially for teachers and fresh students; no teacher backbone is duplicated.
The all-open preflight compares original, repeated original, dense-SVD and
factorized execution on every prepared document, using the numerical-floor
policy below. Ticket 006's original elementwise results remain diagnostics.

| Setting | Declared value |
| --- | --- |
| Independent teacher | Saved factors with spectrum `2*s`, all gates `.5` |
| Independent fresh student initializations | `.2`, `.8` |
| Cutoff teacher | Cutoff `.6*(rank+1)`, temperature `2` |
| Cutoff fresh student initializations | `.3*(rank+1)`, `.85*(rank+1)`, temperature `2` |
| Objectives | Cached projection MSE, then full-model logit MSE |
| Optimizer/scheduler | Adam, learning rate `.01`, constant scheduler, no weight decay/regularization |
| Seeds | Initialization 11, training 13, shuffle 17; split seed remains 7 |
| Batch | Microbatch 1, accumulation 8 |
| Limits | 400 layer steps/run, 200 logit steps/run; 8 runs, at most 2,400 updates |
| Wall-time cap | 3,600 seconds including model setup, teacher caching and evaluation |
| Curves/checkpoints | Log every 10 steps, fitting-only diagnostics every 50, checkpoint every 100 and final |
| Selection | Fixed-budget final state; no check-driven tuning or selection |

The general 008 runtime is PyTorch 2.14.1+cu126, Transformers 5.20.2 and Accelerate
1.11.0. Original LASER remains in `.venv-laser` with PyTorch 2.8.0+cu126 and
Transformers 4.57.6. The recovery run records that runtime difference and uses
FP32, eager attention, disabled TF32, disabled gradient checkpointing and no
training KV cache. It does not synchronize or replace the LASER environment.

## Reductions and interpretation

Protocol version 2 calibrates reconstruction separately from learning. Four
unpadded forwards per document measure original repeatability, dense-SVD versus
original outputs, factorized versus original outputs and factorized versus
dense-SVD outputs. The same saved factors supply both reconstructed paths; no
new SVD or backbone copy is needed. Only current-document tensors stay resident.

The reconstruction allowance is fixed before optimizing any gates:

```text
floor = max(
    maximum dense-SVD/original logit NMSE on fitting documents,
    maximum original-repeat logit NMSE on fitting documents,
    float32_epsilon**2,
)
allowance = 10 * floor
```

Calibration must produce an allowance `<=1e-8` NMSE (relative L2 `<=1e-4`).
This fixed ceiling prevents a large defect from legitimizing itself. Each fitting
and check document must then have factorized/original and factorized/dense-SVD
logit NMSE at or below that same allowance. Check errors do not set the floor.
The weight relative-Frobenius bound `1e-5` and original elementwise projection
output bound remain required. Original elementwise logit flags remain reported
without determining protocol-2 acceptance.

This changes ticket 010's original-model reconstruction gate while preserving
ticket 006's thresholds and the following teacher/student learning criteria.
The initial failures remain recorded under their original acceptance rule.

`LayerOutputMSE` sums squared differences between student and cached teacher
projection outputs on valid positions. Its denominator is valid positions times
projection output width. Inputs to that projection are cached from the teacher;
with a single intervened matrix, its upstream inputs remain unchanged.

`FullModelOutputMSE` compares all vocabulary logits from the actual student Qwen
forward pass with detached teacher logits. Its denominator is valid positions
times vocabulary size. There is no causal shift or next-token ground-truth loss.
Both objectives explicitly select valid positions before subtraction, excluding
padding even if padded target values are nonfinite. The shared runner uses the
sum of denominators across the complete accumulation window, including unequal
lengths and partial windows.

Reports include raw MSE and normalized MSE (NMSE), defined as the squared-error
sum divided by the teacher squared-output sum. In the original version-2
experiment, each fitting and check partition had to finish with NMSE `<=1e-4`
for projection matching or `<=1e-3` for logits,
**and** at least a 100-fold error reduction from its initial state. Check inputs
are measured initially and finally; intermediate curves use fitting inputs only.
Missing these criteria is a bounded negative result, not permission to expand
the budget, tune on check data or relax a threshold.

Version 3 removes the initial-error reduction requirement. Each fitting and
check partition passes when its final NMSE is finite, nonnegative and at most
`1e-4` for projection matching or `1e-3` for full logits. Initial error and
reduction factors remain diagnostics; neither determines acceptance. Historical
version-2 reports retain their original verdicts, and continuation reports
explicitly use the original protocol version for their historical comparison.

Overall learnability requires at least one passing initialization in **each** of
four combinations: independent/projection, independent/full-logit,
cutoff/projection and cutoff/full-logit. Reconstruction and frozen-state checks
remain required. Each initialization retains its individual absolute-error
verdict. Missing combinations fail. Success demonstrates a successful fit for
each combination; robustness across all starts and exact gate identification
remain separate outcomes.

This scope is a post-experiment revision. The
[recorded reassessment](experiments/gates/recovery-ticket010/learnability-assessment.json)
uses final fitting/check evaluations, preserves the original verdicts and excludes
partial curves. Regenerate it without a model or GPU:

```sh
CUDA_VISIBLE_DEVICES='' uv run --no-sync python \
  experiments/gates/recovery-ticket010/assess_results.py \
  --output experiments/gates/recovery-ticket010/learnability-assessment.json
```

Initial perturbation is reported against identical-target repeated-forward
floors, with a diagnostic flag for NMSE below `1e-3`. Such a small initial error
does not by itself invalidate a fixture. The numerical-floor check requires
initial error to exceed the measured repeat floor by 100-fold; a failure stops
and preserves the measurements for review.

Same-basis teachers define the recovery target. For independent gates,
`2*s*.5=s` is reachable exactly in the saved spectral coordinates, but the saved
FP32 SVD reconstruction can differ from original weights. The report keeps the
original-model SVD output floor separate from repeated same-basis teacher error.
Gate-coordinate errors, spectrum-weighted matrix error, weak-component count
and cutoff error are separate diagnostics. Behavioral recovery need not identify
every weak or unobserved component. No component index is interpreted as a
semantic feature.

### Parameter recovery and longer training

The original version-2 results retain their loss-based acceptance flags.
Parameter identification is measured independently of the initial output error:

| Formulation | Known parameter | Absolute identification tolerance |
| --- | --- | --- |
| Cutoff | `615 = .6*(1024+1)` | `abs(cutoff - 615) <= 1` component |
| Independent | All 1,024 gates equal `.5` | Every gate has absolute error `<=.01` |

These are operational parameter tolerances, not numerical floating-point floors.
Reports also show gate RMSE/mean/max error, matrix relative error and fitting/check
logit NMSE. A multiple of initial loss does not determine parameter recovery.
Small output error alone cannot establish unique parameter identification on a
finite activation sample.

Behavioral recovery and parameter identification are separate outcomes. Expanded
follow-ups retain the original absolute NMSE bounds (`1e-4` for projection
outputs, `1e-3` for logits), require both fitting and check inputs, and drop the
initial-loss ratio. Different gates do not make a behaviorally recovered case
fail. A separate `numerically_near_zero` flag requires NMSE `<=1e-8`; passing the
finite recovery bound is not described as numerical identity. Parameter errors
remain reported even when output recovery passes.

`continue_qwen_recovery.py` extends the three original full-logit cases that
missed the recovery target: cutoff `.3` and independent `.2`/`.8`. It copies
their completed step-200 checkpoints and changes only the declared maximum to
400. Constant schedules with zero warmup have no horizon-dependent learning
rate; other schedules are rejected. The shared runner still validates saved
settings, software, objective, data, target hashes, optimizer, RNG and cursor.
Original metadata describes the original run; a separate migration file records
the new horizon. The original checkpoints are unchanged.

The initial extension permitted at most 600 additional updates and used the remaining
1,425 seconds of the original cumulative 3,600-second GPU budget. It reserves
time to save and evaluate a final optimizer-boundary state if the budget becomes
tight. A budget-limited run is reported as such.

If longer training remains insufficient, fitting data will be expanded in
stages from 32 to 320 and then 3,200 documents, preserving the original eight
check documents and known targets. Each stage needs a persisted source manifest,
explicit compute/storage limits and a separate result; it cannot relabel the
original experiment. Teacher-target storage must remain bounded.

`scaled_recovery.py` implements those stages, with an additional 32,000-document
option. Each stage uses 400 new updates per unresolved case and fresh Adam state;
changing the dataset starts a new experiment rather than a fake exact resume.
Starting gate values come from the preceding stage. All source text, prefix
tokens and original check assignments are revalidated. The first expanded stage
also included projection-matching cases to measure gate identification.
Subsequent stages escalate only cases outside the behavioral bounds; a gate
discrepancy alone is not a reason for more fitting data.

The predecessor report must have status `completed` and a nonempty `recoveries`
mapping. Interrupted, failed, started or budget-limited predecessors are rejected
before loading data or creating output: their absent cases must not silently
disappear from subsequent recovery checks. A completed run that failed the
behavioral bound remains a valid predecessor.

Expanded stages have no GPU wall-time cap. A scalar cutoff already within one
component is not retrained. `OnlineTeacherCollator` temporarily substitutes
frozen known gates, runs a detached teacher forward and restores the original
student Parameter object before backpropagation. It preserves optimizer
references and module modes even on failure. Targets occupy only the accumulation
window in RAM; full-vocabulary targets are not persisted to disk. Small-model
tests compare its targets and gradients with the original cache for both
objectives and both gate families.

Current expanded-stage evaluation batches up to eight documents, while training
remains microbatch 1 with accumulation 8. CPU tests compare batched and individual
reductions on unequal-length inputs. Full-logit target payload per evaluation
batch is at most 311,164,928 bytes; model, reduction temporaries and allocator
overhead are additional. Reports record evaluation batch size and GPU peaks.
Earlier recorded stages used one-document evaluation and retain that provenance.

Frozen backbone/factors/bias hashes must match before and after each run, with
an additional original-backbone check across constructions. Hashing uses small
CPU slices rather than another full backbone snapshot. Checkpoints use 006/008's
gate/factor, optimizer, scheduler, RNG and data-position conventions.

## Target storage and memory bound

Teacher forward passes use one document at a time. Each document's detached FP32
projection inputs/outputs and full-vocabulary logits are immediately saved as
separate CPU files. Layer fitting reads only the layer file. Dataset rows contain
IDs, paths, partitions, token counts and per-file SHA256s. Thus the runner's
initial content fingerprint never loads tensor targets; the collator verifies
file contents and loads just the requested microbatch.

For 64 tokens, vocabulary 151,936, input width 1,024 and output width 3,072:

| Payload | Upper bound |
| --- | ---: |
| Logits per document | 38,895,616 bytes / 37.1 MiB |
| Layer inputs and outputs per document | 1,048,576 bytes / 1 MiB |
| One teacher, 40 documents on disk | 1,597,767,680 bytes / 1.49 GiB |
| Both teachers on disk | 2.98 GiB |
| CPU target tensors during accumulation prefetch | 399,441,920 bytes / 381 MiB |

The CPU bound allows eight prefetched microbatches plus two document-sized
temporary copies. File decoding/hash buffers, Python objects and allocator
overhead are additional. Model/autograd GPU memory is separate and measured by
the shared runner. Cache files and factors stay outside Git.

## Commands

From `science-dl/final-project`, prepare the bounded sample with CUDA hidden:

```sh
CUDA_VISIBLE_DEVICES='' uv run --locked --no-default-groups \
  --group cpu --group dev --group recovery-data \
  python prepare_fineweb_recovery.py \
  --output /tmp/nyu-ticket010-fineweb \
  --dataset-revision 9bb295ddab0e05d785b879661af7260fed5140fc \
  --allow-tokenizer-download
```

This command creates a new directory and refuses to overwrite an existing one.
For a tokenizer failure after acquisition, add `--tokenize-saved` to reuse raw
documents. PyArrow 19.0.1 is pinned in the optional `recovery-data` group.
The maintained sampling code does not require a general dataset framework.

CPU checks:

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  uv run --locked --no-default-groups --group cpu --group dev pytest -q
uv run --locked --no-default-groups --group cpu --group dev \
  ruff check fineweb_recovery.py prepare_fineweb_recovery.py \
  qwen_recovery.py tests/test_fineweb_recovery.py
```

Use only the explicitly assigned physical GPU 1 after the handoff and review.
Use the locked general CUDA environment and existing immutable model cache;
do not switch dependency groups while the environment is in use. Set
`FACTOR_CHECKPOINT` to the validated layer-0 gate checkpoint and
`RECOVERY_OUTPUT` to a new external output directory:

```sh
CUDA_VISIBLE_DEVICES=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  timeout --signal=TERM 3586 \
  uv run --locked python qwen_recovery.py \
  --data-dir /tmp/nyu-ticket010-fineweb \
  --factor-checkpoint "$FACTOR_CHECKPOINT" \
  --output "$RECOVERY_OUTPUT" --gpu-seconds 3586
```

The documented 3,586-second cap leaves room for the 13.85209 setup/run seconds
recorded in the initial zero-update attempts, within the 3,600-second cumulative
limit.

To continue completed cases, with the same CUDA/cache settings and a fresh
external output directory:

```sh
timeout --signal=TERM 1425 uv run --locked python continue_qwen_recovery.py \
  --original-run /tmp/nyu-ticket010-recovery-calibrated \
  --output /tmp/nyu-ticket010-recovery-extended --gpu-seconds 1420
```

Prepare a new expanded dataset without synchronizing a running CUDA environment:

```sh
CUDA_VISIBLE_DEVICES='' uv run --no-sync --with pyarrow==19.0.1 \
  python scaled_recovery.py prepare \
  --original-data /tmp/nyu-ticket010-fineweb \
  --output /tmp/nyu-ticket010-fineweb-10x --fitting 320
```

With the same CUDA/cache settings as the original run, execute a new stage from
the completed original run (or substitute a completed continuation):

```sh
uv run --locked python scaled_recovery.py train \
  --data-dir /tmp/nyu-ticket010-fineweb-10x \
  --original-run /tmp/nyu-ticket010-recovery-calibrated \
  --previous-run /tmp/nyu-ticket010-recovery-calibrated \
  --output /tmp/nyu-ticket010-recovery-10x --steps 400
```

For the next stage, prepare 3,200 fitting documents and use the 10× result as
`--previous-run`, with `--previous-data-dir` pointing to the 320-document data.
This re-evaluates all previous fitting and check documents before selecting cases
to continue. Final reports include the full expanded fitting set as well as the
original 32-document probe used for comparable curves.
Stage reports preserve source hashes, checkpoint provenance,
actual updates/time and frozen-state checks. Cases meeting the behavioral bounds
drop out of subsequent stages. Stages also add updates and fresh Adam state, so
they do not isolate the effect of dataset size. The reused check documents
monitor this adaptive procedure; they are not a new untouched test set.

`report.json` preserves preflight results, floors, initial/final errors, numerical
failures, software and budget usage. Per-run `metrics.jsonl`, `recovery.json`,
`run.json` and final gate checkpoints preserve trajectories and reproduction
metadata. Original capped attempts retain cumulative accounting; expanded stages
record actual time without a GPU wall-time cap. An existing output directory
cannot overwrite an earlier attempt. An outer timeout may leave
`status: started`; treat that as incomplete, never as success.
