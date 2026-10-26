# One-batch task-fitting preparation

**Proposal and CPU scaffolding only; no pretrained task optimization or GPU
execution has occurred for ticket 011.** The full ticket remains incomplete.
The initial settings below require review against controlled recovery before use.

`task_learning.py` writes the concrete provisional proposal, ticket-008-compatible
run JSONs and ticket-006-compatible targets for both families. Its CLI has no
training operation.
`measure_fidelity(handle, batches)` supplies the numerical preflight for a future
execution entry point.
It receives answer-only batches from 007 and does not load weights or data.

## Research configuration

Use `Qwen/Qwen3-0.6B-Base` and tokenizer at immutable revision
`da87bfb608c14b7cf20ba1ce41287e8de496c0cd`, zero-based layer 26 `down_proj`,
with reduced rank 1024. Assert this rank against the loaded matrix before
constructing gates. Keep the original singular values, vectors, bias and backbone
frozen; singular-value scale is exactly 1.

Compare the untouched base, fixed same-matrix `layer26-down_proj-rho0.6` LASER
reference, and the two separately fitted gate formulations. The fixed LASER
rank is `int(1024 * 0.6) = 614`, using the original truncation implementation.
Reuse the exact factors across formulations and the preflight where the shared
interfaces permit it; do not substitute another SVD driver or factorization.

The target was chosen using the full historical calibration search because it
had the lowest answer CE: 6.124202 versus base 6.394129, with accuracy 20.4851%
versus 19.8844%. It was not the accuracy-selected winner. The
[completed report](../../laser/runs/2026-10-24-qwen3-0.6b-counterfact/README.md)
records this access. That gain need not recur on the diagnostic subset.

Load only `load_partition(manifest_path, dataset_path, "diagnostics")` for fitting
and scoring. The shared manifest's SHA-256 is
`07ea67ce53c56acd76101494c389b622a55bc0742b28a459e13f9e33cf5cdb65`.
The proposal copies its exact ordered 24 IDs from eight fitting facts.
Keep the original split seed 7. Use 007's raw prompts and answer-only collator,
context limit 2048 with rejection instead of truncation. Validate raw dataset
bytes/content through 007 before any future tokenization. No test examples or
full fitting/validation partition evaluation is included.

| Setting | Proposed value |
| --- | --- |
| Independent initialization | Every gate 0.9; logit approximately 2.197; derivative 0.09 |
| Cutoff initialization | `0.9*(rank+1) = 922.5`, interior and off the known LASER 0.6 fraction |
| Cutoff temperature | 32 component positions, fixed |
| Initialization / training / shuffle seeds | 11 / 13 / 17 |
| Optimizer | Adam; independent lr 0.001, cutoff lr 0.01; betas 0.9/0.999, epsilon 1e-8 |
| Scheduler / warmup / clipping | Constant / 0 / disabled |
| Weight decay / gate regularization | 0 / none |
| Optimizer steps | 200 per formulation, 400 total |
| Microbatch / accumulation | 1 / 4; answer-token normalization over the update window |
| Repetition | Same 24 examples each epoch, runner's deterministic seeded permutations |
| Generation evaluation | Step 0 and every 25 steps through 200; the same 24 IDs |
| Checkpoints | Initial and final gates; runner resumable checkpoints every 25 steps |
| Runtime | FP32, eager attention, TF32 off, deterministic algorithms, no KV cache or gradient checkpointing |
| Proposed outer wall cap | 3600 seconds total including target preflight and comparisons |

The orchestrator declared this provisional configuration after 009's GPU release;
it still requires review against successful 010 evidence before execution.
The primary cutoff run starts off the known LASER 0.6 fraction so that it tests
discovery rather than starting at the reference intervention. Its scalar logit
is approximately 2.197. The larger cutoff learning rate lets that single logit
move through a meaningful rank range within 200 steps; this is one declared
configuration per family, not a learning-rate sweep. Temperature is in component
positions, not retained-rank fraction. Distant component gates may still be
effectively zero/one. Different initialization shapes do not establish a
matched-perturbation comparison.

The budget entails 800 training-example presentations per formulation,
18 learned-state evaluations plus two reference evaluations, or 480 evaluated
example presentations. Fidelity forward passes are additional and bounded to the
same 24 examples. Use microbatch 1 in fidelity and evaluation to bound temporary
vocabulary-logit storage. Review actual throughput before accepting the time cap.

One learning rate per family is proposed. If loss stalls, inspect masks, the numerical
floor, gate gradients/updates, saturation and 010 evidence. Report the bounded
negative result; propose any changed initialization, temperature or learning
rate for review before another run. Do not silently retry or expand the budget.

## Dependency state and execution gate

Preparation started from `origin/main` at
`f35a4ef20a025a6f6e566a611e5d0b2e6f4aee54` (006/007 already merged).
The feature branch initially incorporated ticket 008 PR #64 at
`8c09f5aea7b22338b84612f217fec556b527336d` via merge commit `8fc2e39`.
It now incorporates the final published dependency
`b8ad81f73f7539d2efefb28aef97ff9e3ddf7a3f` via merge commit `f9fd967`.
008 rebased its branch onto merged 006/007; add/add conflicts were resolved
using its exact final source, tests and reports. CI retains both modules'
coverage.

009 PR #69 was initially incorporated at
`f62500704cd2aee07f4ce5f0c8add802dabfe21b` via merge commit `331f77a`.
Its ancestry includes main at the original integration time,
`cbd85e82378d2c96dc281ac0f829eaf9c0c8a866`; reviewed 008 remains an ancestor.
The published validation-replay fix
`1dd94fb0c1eb028401e01ca7c6f298ee63f8996f` is now incorporated via `c926bc8`.
The 011 PR targets `main` and includes both unmerged dependencies. Review 008/009
before this preparation PR; no merge is authorized by the coordination request.

008's [passing verification](../verification-ticket008/README.md) reports
20 optimizer updates on its approved layer-0 `gate_proj` infrastructure fixture,
including both formulations, frozen-state checks and exact reload/resume.
It establishes runner readiness on that fixture, not successful recovery or
layer-26 fidelity. The preserved layer-27 `gate_proj` numerical failure remains
evidence; this preparation changes neither that target nor its tolerances.
The reusable runner now accepts an explicitly selected single visible CUDA
device. Its CLI and own verification retain their physical-GPU-1 restriction.

009's [standalone parity evidence](../../gate-evaluation/README.md) used
Transformers 4.57.6/PyTorch 2.8.0+cu126. It does not establish compatibility or
numerical parity with 008's Transformers 5.20.2 training runtime. GPU 0 has been
explicitly released by 009; that is not a training handoff to 011.

Current blockers:

- The orchestrator is reviewing 009 integration; task scoring must use its shared
  evaluator under the training runtime, not assume legacy-runtime parity.
- 010 must demonstrate successful controlled recovery for both formulations and
  receive the orchestrator's review.
- The orchestrator must approve the final configuration and explicitly hand off
  physical GPU 0 after 009 releases it. An idle device does not imply permission.
- Then target-specific fidelity must pass on these actual input tokens under the
  recorded training runtime before any optimizer update.

No pretrained model/data download, task fitting, GPU access, or ticket-012 run
is part of preparation. Dependency branches may be incorporated into this feature
branch with exact commits documented here; no other agent's branch is modified.
The PR targets `main` and must remain unmerged pending owner approval.

## Planned integration

Use 008's `RunConfig`, `GateTrainer`, `AnswerCrossEntropy`, metrics, gate-only
checkpoint and resume contracts. Use 006's `load_pretrained`, `apply_gates` and
`factor_artifacts` to reuse the pinned model and original factors. Do not introduce
an optimizer, checkpoint format, tokenization implementation or scoring
implementation here.

For each formulation, the future entry point will construct a fresh frozen model
with original factors, attach 009's evaluator to 008's `(model, optimizer_step)`
hook, explicitly evaluate and save step 0, then train within the total budget.
Periodic fitting metrics remain fitting diagnostics. The final checkpoint is
the declared comparison endpoint. If the runner writes `best/` through its
accuracy/loss/earliest-step ordering, retain it as a fitting-selected diagnostic,
not an independently validated model. Evaluate base and LASER once through 009 on
the identical IDs, tokenizer revision and runtime. Use 009's common metadata,
10-token greedy generation and primary completion-only scoring.

`ValidationEvaluator` intentionally scores the validation partition only. The
011 fitting hook must call shared `evaluate_partition` with
`partition="diagnostics"`, `method="learned"` and the current `trainer.handle`.
This reuses the same scorer and result schema without overriding the validation
hook's partition guard. It must not score the held-out validation subset as a
side effect of this diagnostic. Keep the resume-safe current-handle lookup.

Report base, LASER, each family's initial state and each final state explicitly.
For loss, positive reductions are `initial - final`, `base - final`, and
`LASER - final`; for accuracy, gains are `final - initial`, `final - base`, and
`final - LASER`. Report the initial state's difference from base as well.
An initial-state advantage exists before optimization and is not a learned gain.

Record finite gradients, update norms, gate/cutoff trajectories, frozen-state
digests, ordered IDs, tokenization metadata, factor provenance, software/runtime,
dependency commits and checkpoints. Compare final loss reduction with the
source/dense/factorized CE floor and repeated-source noise. Plot fitting CE and
accuracy, gradient/update norms and gate/cutoff trajectories from shared logs.
Keep raw generations, factors, weights, optimizer states and caches outside Git.
Publish only intentional small aggregate reports/curves and reproducible commands.

Task fitting does not require zero CE, exact LASER gate-pattern recovery or perfect
accuracy. A different gate pattern may have useful behavior. A positive result on
these repeated examples does not establish generalization.

## Combined CPU integration and compatibility

`tests/test_task_learning_integration.py` exercises 008's real shared loader,
gate installation and Trainer, plus 009's `ValidationEvaluator`, on a random
small Qwen model and synthetic CounterFact fixtures. Only Hugging Face acquisition
is replaced with CPU fixtures; immutable-path checks remain active. The fixture
tokenizer represents the metadata returned by acquisition rather than manually
stamping the object after loading. Both formulations exercise uninterrupted
training, interruption/resume, validation selection and 009 reload of the actual
008 `gates.pt` checkpoint envelope. The evaluator uses
`handle=lambda: trainer.handle` and demonstrably follows the replacement handle
on resume. These synthetic validation checks are unrelated to real task scores.

An additional regression interrupts each formulation after step-2 validation
finishes but before checkpoint 2 is saved, then resumes checkpoint 1 in the same
run/output directory. Both formulations reproduced `FileExistsError` before the
009 replay fix. Validation now records `step-2/attempt-000/` and
`step-2/attempt-001/`, preserving the first result and raw rows byte for byte.
The resumed gates must match the interrupted step-2 state exactly, and the
replayed evaluation must emit identical rows before checkpoint 2 is saved.
009's own tests additionally preserve partial attempts; standalone evaluation's
existing-directory rejection remains unchanged.

Two tokenizer metadata shapes are tested:

- Retained immutable vocabulary paths: 009 accepts the loader output, and
  uninterrupted/resumed gate parameters, evaluation scores and checkpoint rows
  agree exactly.
- No `_commit_hash` and no immutable paths: the current shared loader's model
  provenance adaptation succeeds, but 009 correctly rejects the tokenizer before
  creating an evaluation output. The test expects the rejection; it does not
  bypass or weaken identity checks.

The cached pinned tokenizer was also loaded directly, CPU/cache-only, under
Transformers 5.20.2. It lacks `_commit_hash` but retains `vocab_file` and
`merges_file` paths whose extracted snapshot commits both equal the pinned
revision. 009's existing immutable-path fallback therefore accepts its identity.
No pretrained model was loaded for this metadata check, and no identity check
was bypassed. Combined-runtime tokenizer identity is not a current blocker.
The [metadata-check record](tokenizer-metadata.json) stores extracted commits,
software versions and the identity-check result without local cache paths.

Optional upstream hardening: after the shared `qwen_gates.load_pretrained`
verifies both immutable cached configuration paths and loads the tokenizer using
that same revision, preserve `tokenizer.init_kwargs["_commit_hash"] = REVISION`
there. 009's own loader already performs this adaptation. A supplied revision
string on an arbitrary tokenizer is not equivalent evidence. No shared-loader
source change is required for the observed cached tokenizer, so 011 makes none.
If a future tokenizer drops both path and commit metadata, preserve provenance
in that verified loader rather than relaxing 009's rejection.

## Target-specific numerical preflight

`measure_fidelity(handle, batches)` compares original, dense `(U*s)@Vh`, and
all-open factorized execution with the same original factors. It records exact
input IDs/masks, example IDs, source/dense/factorized answer CE, weight relative
errors, projection outputs, all-position logits and valid-token logits. A repeated
source forward measures reference determinism on every supplied batch.
The integration thresholds remain weight relative error `1e-5` and output
`atol=1e-4`, `rtol=1e-4`. Valid tokens and projection outputs must pass;
padding diagnostics are preserved. Dense reconstruction is an additional
comparison, not a reason to relax the factorized/source threshold.

The helper restores modules, gate values and module modes after success/failure.
The future caller must enforce exact proposal IDs, one selected layer-26 matrix,
FP32/no-TF32/eager runtime, record runtime metadata and reject any failed report
before training. CPU fixtures do not establish pretrained layer-26 fidelity.

## Reproduce preparation

The full combined CPU suite passed **223 tests and 11 subtests**, including
11 preparation/integration cases: both complete combined resume paths, the
expected missing-provenance rejection, and both crash-before-checkpoint replay
regressions. Combined lint and formatting passed.
The proposal CLI emits both families' target/run files with the declared settings.
Validation used
PyTorch **2.14.1+cpu**, Transformers **5.20.2**, Accelerate **1.11.0** and
Python **3.13.1**, with CUDA hidden and Hugging Face offline.

Ticket-011 GPU status: **unrun**. There is no layer-26 pretrained fidelity result,
task-training result, generation score, task curve or task checkpoint yet.
008's linked GPU evidence belongs to that dependency's infrastructure fixture.

From `science-dl/final-project`, use this worktree's `.venv` with the locked CPU
and dev groups. This does not access a GPU or load pretrained weights:

```sh
UV_CACHE_DIR=/tmp/nyu-ticket011-uv-cache UV_LINK_MODE=symlink \
  uv sync --locked --no-default-groups --group cpu --group dev
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  uv run --locked --no-default-groups --group cpu --group dev \
  python task_learning.py --output .build/task-learning/proposal-v2
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  uv run --locked --no-default-groups --group cpu --group dev pytest -q
uv run --locked --no-default-groups --group cpu --group dev \
  ruff check task_learning.py tests/test_task_learning.py tests/test_task_learning_integration.py
uv run --locked --no-default-groups --group cpu --group dev \
  ruff format --check task_learning.py tests/test_task_learning.py tests/test_task_learning_integration.py
```

The proposal directory must be new. The generated `*-targets.json` and
`*-run.json` use the existing runner contracts. These files are not training
authorization; no runnable GPU command is published until the dependency and
handoff gates are satisfied. The eventual execution command must switch this
isolated environment to the locked CUDA group only while it is otherwise unused.
