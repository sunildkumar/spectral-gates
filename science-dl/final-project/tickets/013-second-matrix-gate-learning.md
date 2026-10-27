# 013: Learn spectral gates on a second matrix

**Status:** Complete; awaiting PR review. **Dependencies:** 011 complete; reuse 006–009.

Layer-27 independent gates reach **729/2631 validation answers correct
(27.71%)**, versus same-matrix LASER80's 571 (21.70%) and ticket 011's
layer-26 independent result of 681 (25.88%). Learned cutoff reaches 523
(19.88%): it improves answer loss but does not beat LASER accuracy.
Both formulations pass machinery verification; explained FP32 roundoff and
raw strict flags are retained. Final test remains unscored.
See the [results, stopping decisions and figures](../experiments/gates/task-learning/second-matrix/README.md),
[verification](../experiments/gates/task-learning/second-matrix/verification.json)
and [durable checkpoint/factor index](../experiments/gates/task-learning/second-matrix/artifacts.json).

## Question

Does the single-matrix learning result extend to layer 27 `up_proj`, and can
either gate formulation improve on LASER at that location?

Ticket 011 learned gates in layer 26 `down_proj`. Layer 27 `up_proj` is the
original LASER sweep's accuracy-selected winner at 80% retained rank
(`layer27-up_proj-rho0.8`). Its full-calibration accuracy was 23.5039%, versus
19.8844% for the base model. This motivates the target; it does not establish
which matrix is best for learned gates. See the [LASER report](../experiments/laser/runs/2026-10-24-qwen3-0.6b-counterfact/README.md).

## Experiment

- Reuse Qwen3-0.6B Base at the pinned revision, original frozen singular values,
  and the existing CounterFact manifest: all 10,518 fitting prompts and 2,631
  validation prompts. Keep preprocessing, answer-only cross-entropy and the
  shared greedy generation scorer identical to ticket 011. No regularization.
- Train **both** independent gates and the learned cutoff, separately, on
  layer 27 `up_proj` only. Reuse the existing configurable patching, Trainer,
  evaluator and checkpoint interfaces; extend target configuration rather than
  copying a layer-specific training stack.
- Start from ticket 011's established full-data recipe: Adam initial LR 0.3,
  cosine decay, effective batch 128, seeds 11/13/17, independent gates 0.9,
  and cutoff `0.9*(r+1)` with fixed temperature 32. Record exact settings,
  an initial 1,000 updates per formulation and any fitting-only stopping rule
  before execution. No default GPU-hour cap is required. Explain differences
  from the earlier cutoff's 200-update run; do not claim equal compute when it differs.
  Treat 1,000 updates as an initial budget: if fitting is still improving,
  document the next step budget and hypothesis rather than stopping solely on
  elapsed time. Coordinate GPU occupancy under the shared-server guidance.
- Measure full-fitting loss every 100 updates and select checkpoints by fitting
  loss. Score validation after selection; do not use validation to choose the
  learning rate, stopping point or checkpoint. Propose bounded diagnostics if
  optimization stalls rather than silently launching a sweep.
- Compare base, same-matrix LASER at 80% retained rank, and both learned gates
  on identical examples. Include ticket 011's layer-26 results for context,
  keeping matrix choice separate from gate formulation.

## Required verification and deliverables

- Check source/dense-SVD/all-open factorized behavior for this target under the
  [numerical fidelity policy](../AGENTS.md#numerical-fidelity-allows-documented-roundoff).
  Explained harmless roundoff is acceptable; unexplained defects still block.
- Verify only declared gate parameters change, both formulations receive
  gradients/updates, all fitting examples are covered, and saved checkpoints
  reproduce the reported behavior. Retain the selected factors, gate values,
  checkpoint hashes and source identities for tickets 014/015.
- Report initial/selected/final fitting loss, validation loss and accuracy,
  learning curves and gate plots, stopping decisions, elapsed compute and peak
  VRAM. Publish reproducible commands and artifact locations; keep large files
  outside Git.
- Distinguish successful optimization from downstream improvement. Beating LASER
  is a hypothesis, not a required outcome; a sound negative result completes
  the experiment. Failed machinery verifications remain merge blockers.

Validation facts are excluded from gate fitting but were included in historical
LASER matrix selection. Preserve that caveat. Test evaluation requires a
separate owner-directed decision after configurations are frozen.

## Out of scope

Combining matrices, joint training, dropping either formulation, larger models,
new tasks, regularization and broad matrix/hyperparameter searches. Creating
this ticket does not launch GPU work.
