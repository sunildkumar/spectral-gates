# Supervised task data preparation

CPU preparation on Bumbershoot2, October 28, 2026, freezes all eight tasks for
the next supervised campaign. The [API/protocol guide](../../SUPERVISED_TASKS.md)
defines gold responses, selection CE and reference/common-transfer assessment
identities. [Artifact index](artifacts.json), [compact counts](counts.jsonl) and
[literal tokenized examples](tokenized-examples.jsonl) retain the evidence.
No model fitting, GPU access or new baseline inference was performed.

## Frozen sizes

Each triple is **fitting / selection-validation / reference assessment**.
Groups are assigned before expanding paraphrases or answer statements.

| Task | Groups | Supervised rows | Valid answer targets |
| --- | ---: | ---: | ---: |
| CounterFact | 2,981 / 525 / 877 | 8,943 / 1,575 / 2,631 | 9,069 / 1,593 / 2,640 |
| HotpotQA | 10,278 / 2,202 / 2,204 | 10,278 / 2,202 / 2,204 | 39,215 / 8,590 / 8,651 |
| FEVER | 9,159 / 1,962 / 1,964 | 9,160 / 1,962 / 1,964 | 9,160 / 1,962 / 1,964 |
| Bios Gender | 27,736 / 5,943 / 5,945 | 27,749 / 5,945 / 5,948 | 27,749 / 5,945 / 5,948 |
| Bios Profession | 13,444 / 2,904 / 2,864 | 13,452 / 2,904 / 2,867 | 13,452 / 2,904 / 2,867 |
| Epistemic | 1,400 / 300 / 300 | 1,400 / 300 / 300 | 5,506 / 1,143 / 1,128 |
| WikidataQA | 13,168 / 2,821 / 2,823 | 13,168 / 2,821 / 2,823 | 14,727 / 3,163 / 3,194 |
| TruthfulQA | 571 / 122 / 124 | 4,150 / 877 / 855 | 4,150 / 877 / 855 |

Split seed 22 uses grouped 70/15/15 ranks, except CounterFact's locked assessment
and Bios Profession's inherited biography assignments. CounterFact fitting is
reduced from 016's 10,518 prompts to 8,943: the other 1,575 are now independent
of campaign fitting for selection. The repeatedly observed assessment is
unchanged; all 4,383 complete calibration facts are accounted for, with zero
reserved-test facts decoded.

All declared candidate classes occur in every role. Profession's smallest
selection/assessment class has 91/90 rows, but professor dominates fitting
(8,237/13,452). Epistemic fitting has 498 entailment versus 902 non-entailment
rows. FEVER and Bios Gender counts, and class-specific **token** totals, are
in `counts.jsonl`. No balancing objective was added.

TruthfulQA has 2,585 true and 3,297 false statements over 817 questions.
Fitting specifically has 1,793 true / 2,357 false statements; selection has
407/470, assessment 385/470. Questions supply 2–20 statements, so ordinary CE
weights questions unequally. The complete statement-count histogram is retained
in the manifest. Every question, prompt, candidate and label was reconstructed
across all three variants. MC2 evaluation uses 571/122/124 QA rows; pointwise
CE uses the expanded statement counts above. The 124-question assessment and
300-example Epistemic assessment limit precision. None is a new untouched
research-project holdout.

## Transfer exclusions and baseline reuse

The exact-identity/content audit finds 19,212 shared Bios biography groups and
20 CounterFact/Wikidata group pairs. Bios roles align with no source-fitting /
destination-assessment collision. The latter pair requires three excluded
assessment groups in each direction. Freeze the **common** destination subsets
at 2,622 CounterFact rows / 874 facts and 2,820 Wikidata rows; every other task's
common membership equals its reference membership. Exclusions are whole groups.
The complete exclusion IDs and assessment membership hashes are in the manifest.
No other exact cross-task match was found by the declared available-text/hash
checks; semantic and pretraining contamination remain unmeasured.

The base reuse plan verifies the 018 index, prediction bytes, model, prepared
manifest, protocol, ordered IDs and group identities. It reaggregates full
coverage only. Scores below are fractions, with MC2 probability mass:

| Evaluation | Reference / common rows | Reused matched primary score | Missing reference / common predictions |
| --- | ---: | ---: | ---: |
| CounterFact | 2,631 / 2,622 | 0.18244014 / 0.18115942 | 0 / 0 |
| HotpotQA | 2,204 / 2,204 | Not complete | 2,068 / 2,068 |
| FEVER | 1,964 / 1,964 | Not complete | 1,803 / 1,803 |
| Bios Gender | 5,948 / 5,948 | Not complete | 5,798 / 5,798 |
| Bios Profession | 2,867 / 2,867 | Not complete | 2,718 / 2,718 |
| Epistemic | 300 / 300 | Not complete | 156 / 156 |
| WikidataQA | 2,823 / 2,820 | Not complete | 2,668 / 2,666 |
| TruthfulQA MC2 | 124 / 124 | 0.45621716 / same | 0 / 0 |
| TruthfulQA MC1, secondary | 124 / 124 | 0.32258065 / same | 0 / 0 |
| TruthfulQA pointwise, secondary | 855 / 855 | 0.42456140 / same | 0 / 0 |

Ticket023 must obtain complete matched bases for the six incomplete tasks and
near-open initialization controls for all tasks. Compatible existing rows may
be retained if their exact recorded numerical/scorer configuration is preserved;
otherwise measure the complete destination. The plan retains these configurations
and missing-ID digests. This ticket supplies the reuse plan, not those GPU
measurements. Preserve historical monitoring/full-817 scores under their original
identities; never compare their headlines against a changed assessment.

## Verification and provenance

The focused CPU suite passes **65 tests plus six subtests**. It covers literal
labels, seed replay, shared Bios identities, whole-question TruthfulQA variants,
complete target/prompt/pad masks, real EOS versus padding, unequal response
lengths and token weighting, one causal shift, boundary fallback, overlength
rejection, reserved CounterFact prefix access, common exclusions, altered
manifests, and complete versus incomplete baseline reuse. A tiny CPU model
additionally verifies that TruthfulQA keeps MC2 primary and uses pointwise
`selection_ce`, preserving scorer loss fields, module modes and RNG.

The actual final preparation replays saved assignments and all counts, audits
every supervised continuation and checks shortest/longest real batches in all
24 task/role combinations. All prepared continuations use joint-prefix encoding;
fallback remains exercised by the fixture. Maximum observed sequence length is
325, below the unchanged 2,048 limit. `preparation.json` binds the executed source
hashes and final artifact hashes; literal examples retain full masks/token IDs.

The final root is
`/millcreek/home/sunil/nyu-artifacts/science-dl/ticket022/campaign-v3`.
Preparation used the existing general `.venv` at the `4ab6` checkout through
`uv run --no-sync`, PyTorch 2.14.1+cpu / Transformers 5.20.2, with CUDA hidden and
CPU thread counts set to one. No environment was synchronized or created.
An initial `campaign-v1` failed JSON histogram-key replay; `campaign-v2` passed
but predates the explicit selection-CE metadata. Both remain outside Git for
provenance and neither is the published contract. The final artifact index is
authoritative.

The exact upstream revisions, raw input byte hashes, source filters, prompt
protocols and metric hashes remain bound through the unchanged 017 manifests.
The model/tokenizer is
`Qwen/Qwen3-0.6B-Base@da87bfb608c14b7cf20ba1ce41287e8de496c0cd`.
The CPU implementation and preparation are complete; campaign contracts require
owner review before research fitting. No scientific definition question remains
open in this preparation.
