# Does shared evaluation preserve the reference measurements?

The shared evaluator should measure the same completions and answer losses as
the original LASER evaluator, and saving/reloading spectral gates should preserve
those measurements. This check tests that infrastructure before interpreting
results from trained gates. Pretrained checks do not optimize gates or evaluate
the test set; separate CPU training fixtures check runner compatibility.
The [maintained guide](../../GATE_EVALUATION.md) describes the API, output schema,
validation callback, and commands.

## Expected behavior and rationale

| Question | Expected behavior and reason |
| --- | --- |
| Does the wrapper preserve scoring? | Base and fixed LASER rows and aggregate metrics should equal the original evaluator exactly, except timing: the wrapper calls that evaluator on identical IDs with identical batching and numerical settings. |
| Does a gate checkpoint preserve the intervention? | Reloaded and in-memory rows should match exactly because the checkpoint saves the frozen factors and learned gate parameters. |
| Are all-open gates a faithful reference? | Setting every gate to one gives `U diag(s) Vh`, which should reconstruct the original matrix and valid-token outputs within the stated FP32 tolerances. |
| Can validation repeat safely after a crash? | Repeating an optimizer step should retain prior output, produce the same scoring metrics, and restore model modes and parameters. Elapsed time can differ. |
| Does the training runner select and restore the same gates after resume? | With identical settings and restored optimizer/data state, uninterrupted and resumed runs should give matching gate updates, validation metrics, and selected checkpoint predictions. |
| Can the training tokenizer establish its identity? | Its commit marker or retained vocabulary paths should identify the pinned immutable snapshot, rather than trusting a caller-supplied revision string alone. |

## Method

The pretrained comparison's model and tokenizer were pinned to
`Qwen/Qwen3-0.6B-Base@da87bfb608c14b7cf20ba1ce41287e8de496c0cd`.
Each method validated the committed CounterFact
[split manifest](../gates/data/counterfact-split-v1.json) against the original
dataset bytes. All methods used exactly the manifest's **24 diagnostic fitting
IDs** and **first 24 validation IDs**, listed in the
[raw verification report](verification.json). The fitting and validation facts
are disjoint.

The base model used FP32, eager attention, disabled TF32, deterministic algorithms,
and batch size 4. Fixed LASER used layer 26 `down_proj`, retaining 60% rank
(614 components). Both gate formulations used layer 0 `gate_proj`, original
singular values, and shared FP32/`gesvd` factors within each partition:
independent gates initialized to 0.9; cutoff initialized to 614.4 with temperature
8. These are unoptimized fixtures. Each gate checkpoint was saved, restored into
the base model, and rescored.

All-open reconstruction used the first three diagnostic examples and these
thresholds: relative weight error at most `1e-5`, and output element
errors at most `1e-4 + 1e-4 * abs(reference)`. Acceptance follows the
[masked-padding criterion](../../QWEN_GATES.md#acceptance-decision-masked-padding):
valid-token outputs must pass, while all-position diagnostics are retained.
Right-padding-query logits do not enter the cropped answer loss; generation uses
left padding.

The GPU measurements used the validated LASER runtime: PyTorch **2.8.0+cu126**,
Transformers **4.57.6**, tokenizers **0.22.2**, huggingface-hub **0.36.2**,
NumPy **2.5.4**, Python **3.13.1**, CUDA **12.6**, on an RTX 4090 with driver
**560.35.05**. The [runtime record](runtime.json) binds the software, source
hashes, model/data digests, fixtures, scoring configuration, and output hashes.

Separate CPU tests exercise repeated validation steps with completed or partial
prior output, mode/parameter preservation, and standalone output refusal.
The training integration uses a random two-layer Qwen with hidden size 8,
both gate formulations, and two optimizer updates. A run stopped after update
one is resumed from its checkpoint and compared with uninterrupted training;
a partial validation attempt is retained, and the runner-selected gate artifact
is reloaded and rescored. These tests run on CPU in the general `.venv` with
PyTorch **2.14.1+cu126**, Transformers **5.20.2**, and Accelerate **1.11.0**.
The original evaluator subset is checked separately in `.venv-laser`.
A tokenizer-only check reproduces the training loader's configuration-path
verification and `AutoTokenizer.from_pretrained` call using Transformers
**5.20.2**, tokenizers **0.23.3**, and huggingface-hub **2.3.0**. It loads no
model or CUDA device.

## Measured results

Base and fixed LASER matched **every original-evaluator row and aggregate metric
exactly**, excluding elapsed time, on both subsets. Both saved gate formulations
also reproduced their in-memory rows exactly on both subsets. These comparisons
include completion text, primary/diagnostic correctness, summed/mean NLL, token
counts, and boundary mode; no numerical tolerance was relaxed.

| Partition | Method | Primary accuracy | Token-mean answer CE |
| --- | --- | ---: | ---: |
| Diagnostics, 24 | Base | 33.3333% | 5.816842417 |
| Diagnostics, 24 | Fixed LASER, layer 26 | 41.6667% | 5.489833911 |
| Diagnostics, 24 | Independent fixture, layer 0 | 33.3333% | 5.764268080 |
| Diagnostics, 24 | Cutoff fixture, layer 0 | 33.3333% | 5.795443162 |
| Validation, 24 | Base | 25.0000% | 7.018105048 |
| Validation, 24 | Fixed LASER, layer 26 | 29.1667% | 6.541082631 |
| Validation, 24 | Independent fixture, layer 0 | 20.8333% | 7.006148131 |
| Validation, 24 | Cutoff fixture, layer 0 | 25.0000% | 6.996915335 |

Both gate formulations produced the same all-open reconstruction measurements:

| Check | Measured result |
| --- | --- |
| Weight relative error | `5.049698302e-6`, pass |
| Valid projection-output maximum absolute difference | `1.907348633e-5`, pass |
| Valid-token logit maximum absolute difference | `1.029968262e-4`, pass under the combined absolute/relative threshold |
| All-position logit maximum absolute difference | `3.914833069e-4`, strict check fails |

**The strict all-position failures remain failures in the raw report**, including
each reconstruction's `passed: false`. No valid-token check failed. The overall
verification's `passed: true` refers to the masked-padding acceptance criterion,
not all-position fidelity.

The full CPU suite passed **219 tests and 11 subtests**; Ruff and formatting
checks passed. The [retained test output](cpu-tests.txt) records that final suite.
The [legacy evaluator subset](laser-cpu-tests.txt) passed **113 tests and
11 subtests** in `.venv-laser`; its two training integration cases skip because
that environment does not install Accelerate.
Repeated-step regression cases preserved completed and partial outputs and
returned identical metrics except elapsed time, with exact mixed-mode/parameter
restoration. Both training integration cases produced matching resumed and
uninterrupted gate updates, identical selection state and validation metrics
except timing, and exactly matching selected-checkpoint prediction rows.

The [tokenizer inspection](tokenizer5-inspection.json) found no commit marker,
but both `vocab_file` and `merges_file` retained paths inside the exact pinned
snapshot; `tokenizer_file` was `None` and the model name matched. These values
satisfy the existing identity fallback without changing the loader or relaxing
the check.

The pretrained verification exited successfully after **72.483 seconds**, including
model loading, SVD, scoring, reference comparisons, and checkpoint IO.
Peak allocated memory was **2,689,128,960 bytes**; peak reserved memory was
**2,805,989,376 bytes**.

## Reproduction and evidence

Use the environment and commands in the [evaluation guide](../../GATE_EVALUATION.md#verification).
The pretrained check was run with these settings from `science-dl/final-project`:

```sh
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-laser"
uv sync --locked --no-default-groups --group laser --group dev
export HF_HOME="/path/to/immutable/model/cache"

timeout 1800s env CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 \
  uv run --locked --no-default-groups --group laser \
  python experiments/gate-evaluation/verify.py \
  --dataset /path/to/counterfact.json \
  --manifest experiments/gates/data/counterfact-split-v1.json \
  --output .build/gate-evaluation-verification
```

The original scoring outputs and checkpoints are local regenerable artifacts
under `.build/gate-evaluation-verification/`; the runtime record retains their
SHA-256 hashes. `verification.json` preserves the measured comparisons and
failures. The source hashes in `runtime.json` identify the GPU-measured
implementation; callback attempt-directory behavior is covered separately by
the CPU regressions. CPU environments, commands, and tested source hashes are
recorded in [cpu-runtime.json](cpu-runtime.json). The pretrained scoring and
spectral forward implementations are unchanged by the training-runner integration;
the GPU measurements above remain the original LASER-runtime evidence.

For tokenizer inspection, use a separate environment with the exact tokenizer
package versions above, verify `config.json` and `tokenizer_config.json` snapshot
paths with `cached_file`/`extract_commit_hash`, then load:

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "Qwen/Qwen3-0.6B-Base",
    revision="da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
    local_files_only=True,
)
```

Inspect its `name_or_path` and the commit/vocabulary-path fields retained in
`tokenizer5-inspection.json`. The guide documents how those fields establish
identity.

## Limits

These checks establish evaluation and checkpoint fidelity for the bounded
fixtures, not learned task improvement or generalization. All 48 real answers
happen to be single tokens, so token-mean and example-mean CE coincide here;
unequal-length, multi-token, boundary-fallback, causal-shift, and padding-reduction
coverage comes from the CPU tests. The random-model training integration
establishes functional checkpoint/validation compatibility, not pretrained-model
numerical equivalence between the LASER and training runtimes.

The padding failure prevents a claim of all-position logit fidelity or parity
for an objective consuming padded logits. The fixed layer-26 LASER reference
was selected using historical full-calibration results, including the subsequently
defined validation subset; these validation scores are not independent of that
selection. The layer-0 gate fixture is not a comparison of trained methods on
the same target matrix. No test-set performance was measured.
