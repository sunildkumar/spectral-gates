# One-batch task-fitting verification

**DO NOT MERGE — required verification failed.**

The required all-open layer-26 fidelity check fails on all 24 fitting examples
for both gate formulations under the existing FP32 SVD protocol. Base/LASER
scoring parity passes. A diagnostic FP64 SVD construction passes the original
output checks after casting its factors to FP32, but has not replaced the
production protocol. Task optimization has not started; ticket 011 is incomplete.
The next step is an explicit decision on adopting higher-precision factor
construction, followed by production verification before fitting.

## Question and method

A full-rank spectral layer with every gate open should reproduce the original
linear map. Establish that property before interpreting a change in task loss as
learning. Compare the untouched source, an exact repeat of the source, dense
`(U*s)@Vh`, and the open factorized layer on identical answer-only inputs.
Check the selected projection and valid-token logits, not just the matrix norm
or aggregate answer loss. Each example is evaluated separately without padding.
The helper restores source modules, gate values and modes after measuring.

Use `Qwen/Qwen3-0.6B-Base` and tokenizer at immutable revision
`da87bfb608c14b7cf20ba1ce41287e8de496c0cd`, zero-based layer 26 `down_proj`,
rank 1024, original unscaled singular values and CUDA `gesvd`. The two
formulations reuse exactly the same saved factors. Bounds are unchanged:
weight relative error at most `1e-5`, and elementwise output agreement with
`atol=1e-4, rtol=1e-4` against the reference. A small global relative error does
not imply that every output element satisfies this bound.

Only the saved diagnostic partition is loaded: 24 examples from eight fitting
facts, split seed 7, exact ordered IDs from the shared manifest whose SHA-256 is
`07ea67ce53c56acd76101494c389b622a55bc0742b28a459e13f9e33cf5cdb65`.
The loader validates dataset bytes/content. The answer-only collator uses a
2048-token context limit and rejects overlong inputs. No test examples or full
fitting/validation partition evaluation are included.

The target was selected using the historical calibration search for its lowest
answer CE: 6.124202 versus base 6.394129, accuracy 20.4851% versus 19.8844%.
It was not the accuracy-selected winner. The
[search report](../../laser/runs/2026-10-24-qwen3-0.6b-counterfact/README.md)
records that calibration access. Neither this target selection nor the results
below establish generalization.

## Measured fidelity failure

Both formulations give identical open-gate measurements:

| Comparison | Projection failures / 24 | Logit failures / 24 | Maximum absolute projection difference | Maximum absolute logit difference |
| --- | ---: | ---: | ---: | ---: |
| Repeated source versus source | 0 | 0 | 0 | 0 |
| Dense reconstruction versus source | 24 | 23 | 0.00135803 | 0.000456810 |
| Open factorized versus source | 24 | 22 | 0.00144958 | 0.000446320 |
| Open factorized versus dense | 0 | 0 | 0.000488281 | 0.000139236 |

The reconstructed weight's relative error is `6.15089175e-6`, which passes the
weight bound. Maximum absolute error alone does not determine the output verdict:
the elementwise allowance also depends on the reference magnitude. All 24
examples fail the complete check because their selected projection fails.

The frozen source is unchanged and its repeated forward pass is bitwise exact.
The factorized layer agrees with its dense reconstruction under the output
bounds. Together these controls localize the discrepancy to reconstructing the
source matrix from the FP32 factors, rather than stochastic model execution,
optimizer behavior or gate learning.
Maximum per-example answer CE differences are `2.47955322e-5` nats/token for
dense versus source and `2.09808350e-5` for factorized versus source. Those small
loss differences do not waive the required projection/logit checks.

### Precision investigation

`diagnose_precision.py` reuses the failed check's saved factors and exact inputs,
then decomposes the same source weight using FP64 `gesvd`. It changes neither
the production implementation nor the output thresholds. The fresh factors are
cast to FP32 before installation; all model forward computations remain FP32.

| Reconstruction | Relative weight error |
| --- | ---: |
| Original FP32 factors, FP32 product | `6.15089175e-6` |
| Original FP32 factors, FP64 product cast to FP32 | `6.11411178e-6` |
| FP64 SVD and product, cast to FP32 | `0` |
| FP64 SVD factors cast to FP32, FP32 product | `6.78279662e-7` |

With the fresh factors, all 24 examples pass every original comparison, and the
source remains unchanged. This supports factor-construction precision as the
cause on this matrix and runtime: increasing only recomposition precision barely
helps, whereas increasing SVD precision resolves the observed failures. It does
not establish fidelity for other layers, runtimes or trained gates. The FP64 SVD
took 0.307 seconds; the complete diagnostic took 22.35 seconds. Alternate factors
are diagnostic only and are not adopted for task training.

## Reference scoring

On physical GPU 1, the shared evaluator reproduces the original evaluator's rows
and aggregate metrics exactly, excluding elapsed time, for both the base and
fixed same-matrix LASER intervention. LASER retains `int(1024*0.6) = 614`
components using the original truncation implementation.

| Reference | Answer CE, nats/token | Generation accuracy |
| --- | ---: | ---: |
| Base | 5.8168413043 | 8/24 (33.33%) |
| Fixed LASER | 5.4898383468 | 10/24 (41.67%) |

All answers have one scored token here. Generation uses the shared evaluator's
original greedy settings. The source weights are unchanged after intervention.
These fitting-subset reference gains are not learned gains or held-out results.

## Evidence and runtime

[gpu-verification.json](gpu-verification.json) preserves original verdicts,
tolerances, per-example comparisons, immutable model/data identities, software
versions, source hashes, frozen-state checks and the precision investigation.
Exact token arrays are replaced by content hashes for the committed archive;
raw reports and local initial factor checkpoints remain under ignored `.build/`.
No model weights, raw dataset, prompts or token arrays are committed.

The feature branch is rebased onto merged tickets through 010 at `origin/main`
commit `35205b6712937a261476dab8246f059f407f848f`.
The checks used two RTX 4090 GPUs, driver 560.35.05, PyTorch 2.14.1+cu126,
CUDA 12.6, Transformers 5.20.2 and Accelerate 1.11.0. Each process exposed one
GPU: fidelity on physical 0, references on physical 1, then precision on physical
0. FP32/eager model execution, TF32 disabled, deterministic algorithms, seed 11,
no KV cache, no optimizer updates. Original fidelity and reference checks took
59.81 and 49.06 seconds wall time, respectively. Each had a 600-second internal
budget and 630-second outer timeout. All processes have exited.

The full CPU suite passes after the rebase: 269 tests and 11 subtests, both in
the locked CPU runtime and in the locked CUDA runtime with CUDA hidden. The
integration fixtures cover actual shared loader, trainer and evaluator behavior,
including exact resume and replay after a validation-before-checkpoint crash.
These checks establish infrastructure behavior, not pretrained task learning.

## Reproduction

Run from `science-dl/final-project`. Keep the default `.venv` in its locked CUDA
and dev configuration; never synchronize environment groups while jobs use it.
Set `HF_HOME` to a populated immutable model cache and `COUNTERFACT_PATH` to the
original CounterFact JSON. The scripts use cached model files only. Choose new
output directories; existing outputs are intentionally not overwritten.

```sh
uv sync --locked --no-default-groups --group cuda --group dev
export HF_HOME=/path/to/huggingface-cache
export COUNTERFACT_PATH=/path/to/counterfact.json
export HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false

CUDA_VISIBLE_DEVICES=0 timeout --signal=TERM 630 uv run --no-sync --locked python \
  experiments/gates/task-learning/verify.py --mode fidelity --physical-gpu 0 \
  --dataset "$COUNTERFACT_PATH" --output .build/task-learning/layer26-fidelity-v1
# Expected exit 1 under the recorded FP32 SVD protocol; retain its report.

CUDA_VISIBLE_DEVICES=1 timeout --signal=TERM 630 uv run --no-sync --locked python \
  experiments/gates/task-learning/verify.py --mode references --physical-gpu 1 \
  --dataset "$COUNTERFACT_PATH" --output .build/task-learning/layer26-references-v1

CUDA_VISIBLE_DEVICES=0 timeout --signal=TERM 630 uv run --no-sync --locked python \
  experiments/gates/task-learning/diagnose_precision.py \
  --dataset "$COUNTERFACT_PATH" \
  --original-report .build/task-learning/layer26-fidelity-v1/verification.json \
  --factor-checkpoint .build/task-learning/layer26-fidelity-v1/independent-initial-gates.pt \
  --output .build/task-learning/layer26-precision-v1

uv run --no-sync --locked python experiments/gates/task-learning/summarize_verification.py \
  --fidelity .build/task-learning/layer26-fidelity-v1/verification.json \
  --references .build/task-learning/layer26-references-v1/verification.json \
  --precision .build/task-learning/layer26-precision-v1/precision-diagnostic.json \
  --output .build/task-learning/gpu-verification.json
```

## Proposed fitting configuration, not executed

`task_learning.py --output NEW_DIRECTORY` emits provisional run JSONs and gate
targets. It has no training operation. Its historical execution-blocker metadata
is not a current dependency status; the measured fidelity failure above is the
current block. The proposal's numerical configuration remains unmodified.

| Setting | Proposed value |
| --- | --- |
| Independent initialization | Every gate 0.9 |
| Cutoff initialization / temperature | `0.9*(1024+1) = 922.5` / 32 component positions |
| Initialization / training / shuffle seeds | 11 / 13 / 17 |
| Optimizer | Adam; independent lr 0.001, cutoff lr 0.01; betas 0.9/0.999, epsilon 1e-8 |
| Scheduler / warmup / clipping | Constant / 0 / disabled |
| Weight decay / gate regularization | 0 / none |
| Optimizer steps | 200 per formulation, 400 total |
| Microbatch / accumulation | 1 / 4; answer-token normalization over each update window |
| Repetition | Same 24 examples with deterministic seeded permutations |
| Generation evaluation / checkpoints | Step 0 and every 25 steps through 200 |
| Proposed overall wall cap | 3600 seconds including preflight and comparisons |

The cutoff starts away from the known LASER fraction; this is a proposed discovery
check, not recovery of an imposed cutoff. Different gate shapes are not a matched
perturbation comparison. Once fidelity is resolved, compare base, fixed LASER,
initial gates and final gates separately. Measure fitting loss beyond the observed
numerical floor, finite gradients/updates, gate trajectories and frozen-state
integrity. No trained metrics, learning curves or trained checkpoints exist yet.
Review initialization and learning-rate choices against the merged controlled
recovery evidence before executing; do not silently expand a failed run.
