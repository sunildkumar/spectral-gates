# Accepted numerical controls for the fresh 1.7B basis

The new `6ef72ee…` factor basis passes every predeclared required numerical,
prediction, initialization and state check. Acceptance is limited to these
zero-update fixtures. Training/recovery/long-shape qualification, fitting and
4B GPU work remain unapproved.

The auditor independently inspected all seven forms, all 280 raw scored rows,
four numerical cases per form and all 84 layer captures per case. Inputs, labels,
masks, token/group membership, tokenizer identity and scorer arithmetic verify.
Direct recomputation from archived tensors and task rows gives:

| Comparison | Maximum valid-output relative error | Maximum numerical CE difference | Maximum task-row CE difference |
| --- | ---: | ---: | ---: |
| Dense/source | 7.02268e-6 | 2.45571e-5 | 3.52859e-5 |
| Factorized/source | 3.96867e-6 | 2.38419e-5 | 2.30074e-5 |
| Factorized/dense | 7.31846e-6 | 1.70469e-5 | 2.84910e-5 |

The relative limits remain `<1e-4` against source and `<1e-5` for
factorized/dense; every numerical, task-row and selection CE difference is
`<1e-4`. All reconstruction predictions match. Maximum per-row primary-score
effects against source are `5.77170e-6` for dense and `2.12058e-6` for factorized.
On the previously failing Bios profession row, dense/source CE difference is
`7.62939453125e-6` and factorized/source is `-2.86102294921875e-6`.

Source-repeat and zero LoRA match complete source tensors, raw task rows and
metrics exactly. The bare-source numerical archive and task rows/metrics also
match the old-basis run exactly, confirming unchanged source execution.
All seven forms preserve frozen weights, adapter state and restored source;
all execution tensors return to CPU. All outputs, losses and adapters are finite,
with zero gradients and optimizer steps. The post-run independent hash check
verifies all 84 new factor files against their manifest.

Both near-open forms pass full-rank attenuation/profile checks. Their intentional
initialization effects change 10 independent-gate predictions/completions and one
cutoff prediction/completion. They are recorded separately from reconstruction
identity criteria. Trainable counts remain 172,032 independent, 84 cutoff and
688,128 LoRA. Peak allocated/reserved GPU memory is 8,520,845,824 /
9,200,205,824 bytes; this short-shape forward measurement does not qualify training
or 2048-token memory behavior.

Strict-allclose flags remain false for reconstructed outputs: 44 dense/source,
28 factorized/source and 46 factorized/dense valid-output comparisons fail that
diagnostic. These count comparisons, not individual tokens. The original flags
are retained verbatim. Under the policy declared before this run, acceptance uses
the unchanged relative/CE/prediction/primary/state requirements and exact
source-repeat/LoRA requirements. Every required check passes; no tolerance,
raw result or criterion was waived.

The immutable acceptance artifact is:

`/millcreek/home/sunil/nyu-artifacts/science-dl/scaling/preparation/1.7B-fp64-svd-cast-r1/scientific-numerical-acceptance-v2.json`

SHA-256:
`dac56bc9477bf659d3be78439273b4cf58fb4b36763eb00aacac50d33c380f5c`.
It binds all exact factor paths/hashes, the model manifest, control/source/bundle
evidence and independent reader. Its `accepted_roundoff=true` is separate from
the unchanged raw controls' `accepted_roundoff=false`. A
[repository copy](scientific-numerical-acceptance-1.7B-r1.json) preserves identical
bytes. The original `0ce20df…` basis remains failed and unaccepted; its factors,
criteria, flags and failed runs are unchanged.

The [raw review](actual-strict-controls-r1.json) and reader/log are preserved under
`scaling/audit/review-v13/`. Controls SHA-256:
`5772b0b9cf2bc9cd6f4ceea7c21264b208b75ae723e68f76aebd87edacb41d18`.
The source and exact launch are bound in the
[strict launch review](fp64-strict-launch-r1.md).

The lead may CPU-freeze plans using this genuine artifact and the
[reviewed qualification recipe](fit-recipe-preflight-r1.md). Root must review
actual results, final exact plans and allocations before any GPU fit qualification.
Four selection groups per task and the short numerical fixtures establish this
bounded control result, not full-dataset equivalence or convergence.
