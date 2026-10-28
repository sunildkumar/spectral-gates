# All-MLP fitting protocol

Fit independent gates and smooth cutoffs in separate runs on every `gate_proj`,
`up_proj` and `down_proj` across all 28 blocks of
`Qwen/Qwen3-0.6B-Base@da87bfb608c14b7cf20ba1ce41287e8de496c0cd`.
The 84 matrices each have 1,024 reduced-SVD components. Only 86,016 independent
logits or 84 cutoff logits are trainable; factors, singular values, biases and
the original backbone remain frozen.

Reuse the original layer-26 `down_proj` and layer-27 `up_proj` factors from
ticket013. Compute each missing FP32 reduced CUDA `gesvd` factorization once.
Record source-weight and factor tensor identities, checkpoint byte hashes,
resolved paths, shapes and counts. Share these immutable factor sources between
formulations. Preserve historical executed-source snapshots.

Independent starts are compared at 0.99 and 0.999 on the fixed 24 fitting
diagnostics before any validation access. Prefer 0.99 unless its diagnostic
answer CE exceeds source by more than 0.1 nat and 0.999 has lower CE. Retain both
measurements, completions, output differences and per-target gradient norms.
This operational threshold makes the fitting-only diagnostic decision explicit.
Cutoffs use temperature 32, initial `c=r+32*log(99)` and fixed bound
`C=r+64*log(99)`, with `b=logit(c/C)`. The last initial gate is 0.99; earlier
gates are more open. Legacy checkpoints retain `C=r+1`.

Use the shared configurable `full_fitting.py`, `GateTrainer`, answer-only
collator, manifest and evaluator. Train on all 10,518 fitting prompts with
answer-only CE, Adam LR 0.3, betas 0.9/0.999, epsilon 1e-8, zero weight decay,
regularization and clipping, and cosine decay over an initial 1,000-update
horizon. Seeds 11/13/17 are initialization/training/shuffle roles in one run per
formulation. They are not three independent replications.

Profile worst-length backward and generation first. Keep FP32/eager computation
and effective batch 128 by reducing microbatch and increasing accumulation if
needed. As in earlier runs, final accumulation windows at epoch boundaries may
contain fewer examples. Record the actual exposure. Use physical GPU 0 for
independent gates and GPU 1 for cutoffs, rechecking occupancy before launch.
Do not change another user's jobs or environments.

Measure full-fitting CE at step 0 and every 100 updates. Select minimum
fitting CE, earliest exact tie. From step 300, stop when
`(B[t-200]-B[t])/B[t-200] < 0.001`, where B is best measured full-fitting CE
through that step. Zero fitting loss is terminal. Validation, minibatch losses
and elapsed wall time do not control stopping or selection. Justify any
extension from fitting evidence; no wall-clock cap or automatic new sweep.

### Continuation after exhausting a horizon

The initial runs were launched with a 1,000-update cosine horizon. Following
the owner's instruction to continue learning despite flat validation monitoring,
the continuation policy was recorded while the initial fits were still running:
if a completed horizon has not met the relative fitting-loss stop criterion,
extend its total horizon by 500 updates. Repeat this assessment using fitting
loss alone. A plateau or zero fitting loss remains terminal. No elapsed-time
or validation criterion determines these decisions.

`continue_all_mlp.py` reuses the unchanged fitting driver and shared Trainer.
It preserves Adam moments, saved RNG and data cursor and permits only the
recorded horizon change in resume identity. The restored optimizer uses its
saved learning rate for the first resumed update; subsequent cosine rates use
the extended total horizon. This raises the learning rate after the exhausted
cosine and is an explicit schedule change, not an exact continuation of its
original curve. It is not a learning-rate sweep. Archive each completed segment's
report, actual driver sources and fitting-only decision; retain its scorer
outputs in distinct directories. Continue the same two-checkpoint rolling
retention policy without duplicating immutable factor inputs.

For future studies, choose a longer fixed horizon before launch and allow the
existing full-fitting-loss callback to stop the run, avoiding adaptive changes
to the cosine period.

### Recorded end of this study

On October 28, 2026, the owner requested that independent fitting stop and the
ticket be reported. Its last completed segment reaches 1,500 updates; the
fitting criterion has not converged. An attempted extension to 2,000 had
already failed a startup environment check before any additional updates.
The exact completed report, attempted configuration, decision and console are
preserved separately in [closure evidence](closure.json). Cutoff fitting ends
at 1,000 updates under the declared fitting-loss plateau rule.

The original continuation process reused Python after Transformers changed
`CUBLAS_WORKSPACE_CONFIG` to `:16:8`; the next driver invocation required the
launch value `:4096:8` and rejected the mutation. The corrected helper starts
each subsequent horizon in a fresh process with its original launch environment.
This correction was not used for the reported fits. Historical executed-source
snapshots and hashes remain distinct from current code.

Monitor all 2,631 validation prompts at step 0, every 100 updates, final without
duplicate evaluation, and after fitting-selected checkpoint reload. Log
token-weighted answer CE, greedy accuracy, correct count, coverage and duration.
Preserve modes, RNG and training data position, completed history and partial
attempts. Record initial/selected/final fitting and validation behavior.
No final-test scoring occurs.

Use the existing self-contained checkpoint format and retain only the newest
two resumable checkpoints plus initial, selected and final states. Validation
does not independently save full checkpoints. Do not introduce factor-reference
storage infrastructure. Recheck disk before factor generation and fitting;
never remove prior experiments or another user's artifacts.

Require exact target coverage, gate-only optimizer membership, finite gradients
and updates during learning, frozen state, and all-target reload/resume checks.
Individual zero gradients near convergence are allowed. Retain strict numerical
flags and source-repeat/dense/factorized controls; documented harmless FP32
roundoff is acceptable under the repository policy. Unresolved consequential
errors block readiness.

Compare fixed base and original LASER accuracy winner (zero-based layer 27
`up_proj`, retaining 80% of singular components), each learned single matrix,
unchanged composition and jointly fitted pair. Reuse scores only after
scientific metadata checks. Coverage, initialization, cutoff range and compute
all differ from historical runs, precluding a placement-only causal claim.
Validation belonged to historical calibration selection and has been observed
repeatedly.

Large artifacts live below
`/millcreek/home/sunil/nyu-artifacts/science-dl/ticket016`.
Run the unchanged general environment with `uv run --no-sync --locked`, leaving
`.venv-laser` untouched. W&B project is `qwen-spectral-gates`, group
`ticket016-all-mlp`; credentials come from the existing ignored `.env` and never
enter reports, command arguments or Git. Local scientific evidence is
authoritative.
