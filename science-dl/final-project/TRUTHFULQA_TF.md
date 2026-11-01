# TruthfulQA aligned true/false follow-up

This separate follow-up selects TruthfulQA checkpoints using the probability of
the correct label under the existing pointwise statement prompt. Previous MC2
campaign reports and checkpoints remain historical evidence and are not edited.

For each original question/candidate statement, preserve the exact ` false` and
` true` continuations and their summed sequence log probabilities. Normalize
these two probabilities, take the gold-label probability, average candidates
within the original question, then average questions equally. The primary metric
is `truthfulqa_tf_correct_label_probability`; it is distinct from MC2 and from
pointwise classification accuracy.

The existing gold-completion CE objective, token masks and token normalization
are unchanged. One pointwise two-candidate pass supplies the new score, gold CE,
pointwise accuracy and diagnostics. Diagnostics include true- and false-class
conditional correct-label probabilities and T/F label mass/log mass. At candidate
level, gold NLL equals discrimination NLL plus negative log label mass. Conditional
probabilities average within each class/question, then over eligible questions;
eligible-question counts accompany them. Diagnostics do not select checkpoints.

Each new validation primary uses the original quarter-epoch cadence, CE tie break,
earliest exact tie and meaningful-progress/grace/patience policy. MC2 remains a
secondary readout at fixed initialization/selected/final states as needed, rather
than being scored at every validation. Seeds, learning rate, microbatch,
accumulation, effective batch, epochs and membership stay fixed. Existing fitting
CE diagnostics retain their original membership (128 fixed fitting rows for the
larger campaigns, historical full fitting role at 0.6B).

Enable this explicitly with a TruthfulQA job's
`truthfulqa_primary_metric = "truthfulqa_tf_correct_label_probability"`.
Unflagged jobs retain their original MC2 selection behavior. Metric and aggregation
identity bind the new protocol separately from the unchanged source pool protocol.
The shared runner retains ordinary per-fit integrity and selected-reload checks;
this follow-up adds no dedicated hardware qualification or new replay experiment.

All nine original TruthfulQA fits lack complete pointwise validation evidence and
retained intermediate states for fair reselection. Fresh fits therefore cover
three sizes × three methods, only TruthfulQA. Missing earlier states are never
replaced by a best-of-survivors checkpoint search. Other 63 task fits are unchanged.
For unchanged source checkpoints, derive the new TruthfulQA destination from
archived pointwise candidate outputs after protocol review. A changed TruthfulQA
source requires its full eight-destination row with proper own/base/initial
controls. Unmeasured LoRA transfer initialization stays unmeasured.

Frozen protocol, source/plan hashes, native-job references, commands and review
receipts live under the shared `scaling/truthfulqa-tf-followup-2026-11-01/`
artifact directory. Plans and GPU work require separate exact review and fresh
host/UUID/process/shared-lease checks. This CPU implementation is not an experiment
result. No geometry, new task/model, seed/rank change or LR sweep is included.
