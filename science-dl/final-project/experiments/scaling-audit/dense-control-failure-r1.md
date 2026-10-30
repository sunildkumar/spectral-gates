# 1.7B dense-control failure and bounded diagnosis review

The subsequent [exact r3 review](diagnostic-recovery-launch-r3.md) accepts
diagnostic collection only. It does not resolve the failure documented below.

**DO NOT MERGE — required verification failed.** The declared per-row
token-mean CE difference must be **less than `1e-4`**. For
`bios_profession:dev:46`, dense SVD versus source produced
**`1.0728836059570312e-4`**, exceeding that bound by
`7.28836059570312e-6`. The wrapper stopped as required and retained the failed
comparison. Scientific acceptance remains false; no acceptance artifact is issued.

## Actual evidence

Independently reconstructed the failed scalar from the two raw task rows:

| Quantity | Source | Dense SVD |
| --- | ---: | ---: |
| Gold answer NLL / token-mean CE (one target token) | 6.103207111358643 | 6.103314399719238 |
| Prediction index | 7 | 7 |
| Primary accuracy | 1 | 1 |
| Top-two candidate log-probability margin | 0.5681056976318359 | 0.5680332183837891 |

Directly checked all **40 source/dense row pairs**: predictions, example/group
identities and input/target-count fields match; answer NLLs and primary scores
are finite. Exactly one row exceeds the required CE bound. Bios profession's
aggregate selection-CE difference is `6.54458999633789e-5`; all task aggregate
selection-CE differences remain below `1e-4`. TruthfulQA's aggregate MC2
difference is `1.0675914795532648e-6`; all per-row primary-score floor checks pass.

Source-repeat numerical outputs have the same byte hash as source, and their
raw task-row files are byte-identical. Numerical fitting-fixture CE differences
remain below the floor, with maximum `5.507469177246094e-5`. Source, repeat and
dense forms all pass frozen-state, adapter-state, CPU-reference residency and
restored-backbone checks. The failure report confirms original CPU factors are
unchanged and optimizer steps are zero.

Read-only comparison with the earlier standalone floor found **all six
single-row source/dense CE values exactly equal**. Recomputed three-row means
agree within `3.98e-8`. This supports consistency on the previously covered
fitting examples; the failed Bios row adds coverage rather than showing a
regression on those earlier rows.

Completed forms are source, source repeat and dense SVD. Factorized all-open,
both near-open families and LoRA zero-update remain **unverified**, not measured
failures. Full coverage and scientific acceptance are therefore incomplete
regardless of how the single dense CE discrepancy is diagnosed.

Raw evidence:
`/millcreek/home/sunil/nyu-artifacts/science-dl/scaling/preparation/1.7B/prediction-controls-4090-r1/`.
Independent arithmetic and evidence hashes:
[dense-control-failure-r1.json](dense-control-failure-r1.json).

## Cause assessment and justified next action

The evidence supports investigating ordinary FP32 reconstruction/materialization
error: source repeat is exact; the forward/scorer path and literal data/counts
match; original-factor reconstruction was already verified; dense weights are
computed as the complete `(U*s)@Vh`; and no parameters changed. The failed row's
loss drift is about `1.76e-5` relative to its source NLL. Its candidate ranking
margin remains much larger than the observed score perturbation.

This does **not** establish harmlessness for all required controls or prove an
implementation defect. In particular, unchanged predictions do not erase the
explicit CE requirement. Do not relabel the failed flag as passing or widen its
bound to complete the run.

Preparation owns the numerical diagnosis and any implementation change.
A bounded comparison is justified on the already declared failed selection row
and fixed source inputs:

1. Preserve original factor/model bytes, current failed output and strict flags.
   Keep FP32/eager model execution, the same labels/token counts and unchanged
   scoring. Retain actual logits/NLLs and candidate scores for the failed row.
2. Separate materialization arithmetic from basis error. Compare the current
   FP32 GPU dense product with a higher-precision CPU product of the **same
   immutable factors**, cast once to FP32 for forward execution. This changes a
   diagnostic control's reconstruction arithmetic, not the saved basis.
3. If needed, a separately identified CPU higher-precision SVD diagnostic may
   measure the original FP32 matrix's reconstruction floor. Never replace
   existing bases silently; any proposed production replacement needs explicit
   versioned factors/manifests, computation/storage precision, provenance and
   review before qualification.
4. A diagnostic continuation of remaining forms may add useful evidence only
   under a separately frozen, reviewed plan that preserves the failed criterion
   and does not publish scientific acceptance or permit fitting. It cannot
   substitute for resolving required failures and completing all checks.

No assessment-driven tuning, model/method change, broad sweep, GPU launch or
duplicated preparation implementation is requested by this review. Root and
preparation should publish the narrow source/input/output plan for independent
review; existing successful unchanged diagnostics need no automatic rerun.

## Proposed diagnostic continuation

The preparer's current `--collect-ce-violations` change is suitable in principle
for a separately sealed **diagnostic collection**, not as a numerical fix.
Its inspected guard permits continuation only for finite CE-floor violations
while preserving relative-output, prediction and primary-score limits. Exact
source-repeat/LoRA identity failures still stop. Frozen-state and nonfinite
failures retain their existing hard stops.

The proposed summary keeps each original `candidate_passed` flag, derives
`roundoff_candidate_checks_passed` from those actual flags and retains
`accepted_roundoff=false`. A successful diagnostic process exit must therefore
not be interpreted as successful qualification.

Independently reviewed committed preparation `da5378e` on a frozen CPU copy.
The **three changed-path tests passed** in 32.22 seconds; 17 unchanged tests
were deselected. They exercise every hard-stop guard and both MLP/attention
end-to-end fixtures, with an injected CE failure completing all seven forms
while retaining false original/candidate/acceptance flags. Root still needs the
exact diagnostic command/source/output seal before launch; this CPU verdict
does not authorize a GPU job.

Collecting the remaining factorized control first is justified: it distinguishes
a dense reference's reconstruction arithmetic from the actual factorized
intervention before proposing any basis replacement. Reuse compatible saved
evidence where simple and safe; a newly declared paired prefix may be recomputed
if needed for the existing helper, with its cost disclosed. Do not add a new
resume framework or rerun the separate standalone numerical-floor diagnostic.
