# 016: Jointly learn spectral gates across all MLP matrices

**Status:** Experiments complete; awaiting PR review. Independent fitting ends
at 1,500 updates by owner request, without claiming convergence; cutoff reaches
the declared fitting-loss plateau at 1,000. Both fitting-selected checkpoints
are retained. Nothing is merged by this ticket's implementation.

The [report and figures](../experiments/gates/task-learning/all-mlp/README.md)
record fitting-selected validation accuracy **48.19%** for independent gates
and **25.92%** for cutoffs, versus **32.04%/21.51%** for the jointly fitted pair.
Independent fitting CE reaches **0.156652**, while validation CE worsens after
its early minimum; the **51.50%** monitored accuracy peak is not selected.
The [verification](../experiments/gates/task-learning/all-mlp/verification.json),
[artifact index](../experiments/gates/task-learning/all-mlp/artifacts.json) and
[reproduction guide](../experiments/gates/task-learning/all-mlp/REPRODUCE.md)
retain coverage, frozen-state, reload/resume, tracking and numerical evidence.

An attempted 2,000-update independent extension failed its environment startup
check before any updates. The completed 1,500-step report was restored exactly,
preserving the failed attempt separately. The continuation helper now starts
later horizons in fresh processes with the original launch environment;
this correction was not used to extend the results. See
[closure evidence](../experiments/gates/task-learning/all-mlp/closure.json).
Final test remains unscored. The specification below preserves the agreed scope.

## Question and coverage

Does coordinating spectral interventions throughout the MLP stack improve on
single-matrix and two-matrix learning?

Target `gate_proj`, `up_proj` and `down_proj` in **every transformer block** of
the pinned Qwen3-0.6B Base checkpoint. Leave attention, embeddings, normalization
and the output head untouched. Save the resolved target list, matrix shapes,
reduced-SVD component counts and trainable parameter counts; omit no targets
silently. Train both formulations separately, with frozen original factors,
singular values, biases and backbone. Use all 10,518 fitting and 2,631 validation
CounterFact prompts, answer-only cross-entropy, no regularization and the shared
greedy up-to-ten-token scorer. Do not score the final test.

## Near-open initialization

- Independent gates default to `g_i=0.99`, with finite logits `logit(0.99)`.
  Before training, compare uniform 0.99 and 0.999 on the fixed fitting diagnostic
  subset. Prefer 0.99 unless its aggregate perturbation warrants 0.999. Record
  initial loss, output differences, gradient magnitudes and the choice before
  optimization. Do not select initialization using validation.
- For cutoffs retain `g_i=sigmoid((c-i)/T)`, `T=32`, and initialize
  `c_init=r+T*logit(0.99)` per matrix, where `r=min(m,n)` is its component count.
  The last component has gate 0.99 and earlier components are more open. This
  places the cutoff approximately 147 positions beyond the spectrum; it does
  not add singular components.
- The old `c=(r+1)*sigmoid(b)` cannot reach that initialization: the final gate
  is at most about 0.508 at temperature 32. Explicitly extend the cutoff range.
  Use `c=C*sigmoid(b)`, with fixed `C=r+2*T*logit(0.99)` and
  `b_init=logit(c_init/C)`. This leaves headroom above initialization while
  permitting cutoffs inside the spectrum. The bound and temperature are fixed.
- Serialize/version the new bound explicitly; old checkpoints must preserve
  their original `r+1` mapping. Verify the intended initial gates, finite
  gradients, interior-cutoff behavior and save/reload before pretrained runs.

These initializations produce different perturbations. Measure actual initial
loss/prediction changes from the base. Report the initialization and cutoff-range
changes alongside coverage; this is not an experiment isolating placement alone.

## Reuse and validation monitoring

Extend the shared target-list workflow, Trainer, collator, checkpoints and scorer;
do not build a separate training stack. Reuse saved original factors for known
targets and compute missing FP32 reduced CUDA `gesvd` factors once, preserving
provenance and sharing them between formulations.

Add a **reusable configurable validation callback** around 009's evaluator,
supporting single-target, two-target and all-MLP runs:

- Score the full validation split at step 0, every 100 optimizer updates and
  the final state, without duplicating an already evaluated final step. Also
  score the fitting-selected checkpoint after reload.
- Log token-weighted answer CE, generation accuracy, correct count, coverage
  and evaluation duration by optimizer step to W&B and local records. Label
  fitting and validation curves separately.
- Validation is monitoring only: fitting loss determines checkpoint selection,
  stopping, learning-rate decisions and extensions. Repeated validation is not
  untouched testing; do not select the best observed validation checkpoint.
- Preserve training/eval modes, RNG state and training data position. Make no
  optimizer updates or persistent parameter changes. Evaluate the active handle
  after resume rather than a stale model. Preserve completed evaluation history
  and partial-attempt evidence without overwriting or needlessly replaying it.
- Add small CPU integration checks for masking, resume, evaluation cadence and
  unchanged training state; document callback configuration for future runs.

## Training and practical stopping

- Profile factor storage, an all-target forward/backward update, evaluation
  memory and throughput first. Frozen factors and activations consume memory.
  Choose microbatch/accumulation for effective batch 128; document any required
  memory/precision strategy change before use.
- Start with Adam LR 0.3, cosine scheduling, seeds 11/13/17 and an initial
  1,000-update horizon per formulation. Measure full-fitting CE at step 0 and
  every 100 updates; select minimum fitting CE with the earliest exact tie.
- Replace the earlier overly strict absolute plateau rule. Proposed default:
  after at least 300 updates, stop when the best full-fitting CE improves by
  less than **0.1% over the preceding 200 updates**. Define this as
  `(B[t-200]-B[t])/B[t-200] < 0.001`, where `B[t]` is the best measured fitting
  CE through step `t`. Record this rule before execution; never substitute
  minibatch loss or validation scores. Zero fitting loss is a terminal case.
- The horizon is an initial budget, not a demand to continue through a clear
  plateau. Report late-stage gains and justify useful extensions using fitting
  evidence. No arbitrary GPU wall-clock cap. Coordinate shared-server occupancy;
  use one owner-assigned GPU per formulation if memory permits.

## Comparisons and required evidence

Compare base, the original LASER winner (layer 27 `up_proj`, 80% retained rank),
each separately learned matrix, unchanged composition from 014, and joint
two-matrix learning from 015. Reuse only compatible reference scores; otherwise
rescore fixed checkpoints. Report initial/selected/final fitting and validation
loss/accuracy, per-target gate/cutoff trajectories, data exposure, compute and
peak VRAM. Include training-time validation curves and practical stopping plots.
Changed initialization, cutoff range and unequal compute must remain explicit.

Verify exact target coverage, gate-only optimization, finite gradients/updates
during learning, frozen-state integrity and all-target checkpoint/reload/resume.
Do not require every gate to move at every step. Apply the
[numerical fidelity policy](../AGENTS.md#numerical-fidelity-allows-documented-roundoff):
preserve raw flags, accept explained harmless roundoff and block genuine defects.
Provide concise reports, figures, complete compact evidence, W&B links, source
and artifact hashes, reproducible commands and persistent large-artifact paths.

Improved validation performance is a hypothesis, not a required positive result;
failed machinery verifications remain merge blockers. Validation facts are
excluded from fitting but belonged to historical LASER selection and have been
observed repeatedly. Final-test scoring requires a separate owner decision with
configurations fixed.

## Out of scope

Attention gates, backbone training, new tasks/model scales, regularization, RL,
exhaustive placement search and automatic additional experiments. Creating this
ticket does not allocate GPUs or launch training.
