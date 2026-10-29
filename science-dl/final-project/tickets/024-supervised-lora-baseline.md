# 024: Compare supervised spectral gates with LoRA

**Status:** Complete: eight full fits pass all 15 checks and independent assessment,
selection/stopping and exposure audits. All 24 pilots and both GPU qualifications
passed. PR95 awaits owner review; no merge performed.
[Final comparison, plots and costs](../experiments/lora/supervised-baseline/results.md).
[Selected checkpoint registry and raw identities](../experiments/lora/supervised-baseline/artifacts.json).
**Dependencies:** Reviewed 021/022 protocol and completed 023 gate results.
The maintained integration includes 023 head `01b7810`; actual GPU execution
retains frozen source `c3b8bd3`. No expansion into unrelated PEFT methods.

## Question and comparison contract

Are the gains from the restricted spectral intervention competitive with a
conventional low-rank adaptation under comparable data and tuning access?
Train a separate LoRA adapter on each of the same eight tasks. Reuse the shared
training/evaluation infrastructure and pinned base checkpoint; do not build an
independent trainer with different loss, split or selection semantics.

Match fitting and selection-validation groups, prompts/responses, masking,
effective batch/target normalization, seed roles, primary score/ties, assessment
membership and evaluation settings from 022/023. Keep the base frozen and train
only the declared adapter tensors; no bias/head/embedding adaptation. Match MLP
placement for the primary comparison. Do not give LoRA a gate learning rate
merely to make hyperparameters identical: allocate a small comparable validation
tuning opportunity and report all pilot/selection cost for both methods.

## Parameter and compute fairness

The owner accepts unequal parameter counts; an exact parameter-matched control
is not required. Match the data, objective, placement and selection procedure,
and report parameter and compute differences. Compute counts from resolved shapes
before fitting. LoRA rank k adds k(m+n) parameters to an m-by-n matrix.

For this model, rank-1 LoRA on all 84 MLP matrices already has **344,064**
parameters, compared with **86,016** independent logits or **84** cutoff logits.
Verify these counts from actual modules. Fractional LoRA rank is not an exact
budget match. Use all-MLP rank 1 as the initial placement-matched baseline and
label its larger budget honestly. Do not present it as parameter-matched.
Do not reduce placement just to match counts or multiply the campaign into a
rank sweep.
Interpret this as a rank-1 baseline, not a claim about the best attainable LoRA
performance across ranks.

Use identity-preserving zero-update initialization for LoRA, and include the
gates' already measured near-open initialization controls. Both formulations
remain in the comparison. Report training targets/updates, selection-validation
access, selected step, runtime and VRAM as well as parameter count. Match the
declared exposure ceiling and early-stop policy, allowing different actual
stopping points; do not force a converged method through an unproductive tail.

## Implementation, verification and result

Use a maintained compatible adapter implementation if it fits the existing
runner; inspect the pinned runtime and avoid unnecessary framework changes.
Verify zero-update behavior, adapter-only optimizer membership, loss/count
equivalence, frozen-state integrity and save/reload/resume before research runs.
Do not synchronize environments used by other jobs or silently quantize one
method. Reuse the accepted numerical policy.

Deliver per-task base/gates/LoRA comparisons using selected checkpoints on the
same assessment rows, with full tuning budgets, counts and costs. Preserve
paired per-group outputs for uncertainty analysis and 025. Mixed or inferior
gate results are valid; no assessment-driven retuning to rescue a headline.
Keep all artifacts reviewable and no automatic merge.
