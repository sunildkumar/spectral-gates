# 022: Define supervised targets and shared task partitions

**Status:** CPU implementation/preparation complete; awaiting PR/protocol review.
**Evidence:** [API/protocol guide](../SUPERVISED_TASKS.md),
[counts, checks and baseline reuse plan](../experiments/supervised-tasks/README.md).
**Dependencies:** 017 prepared pools/scorers, 018 baseline
identities and the task interface agreed with 021. Can proceed alongside 021.

## Goal

Make fitting on each of the eight existing tasks unambiguous before scaling.
Reuse frozen prompts, tokenizer, source revisions, generation/candidate scorers
and original grouping. An evaluation adapter is not automatically a training
adapter. Do not introduce new benchmark families or prompt engineering.

## Supervised objective and targets

Use causal cross-entropy on the gold response tokens only, excluding prompt and
padding; shift once, retain real EOS according to the declared response policy,
and normalize over valid targets across the accumulation window. Preserve
leading-space and joint-tokenization boundary semantics. Training on a gold
label string differs from discriminative candidate classification; name it
accurately. Keep evaluation's existing candidate likelihood rules unchanged.

| Task | Supervised response | Primary evaluation | Definition work |
| --- | --- | --- | --- |
| CounterFact | Original true factual target; original prompt and paraphrases grouped | Existing completion accuracy | Reuse answer-only semantics and preserve the locked LASER partition. |
| HotpotQA | Prepared reference answer to the existing question-only prompt | Existing completion accuracy | Closed-book: do not add supporting documents or train supporting-fact labels. Preserve answer-length filtering. |
| FEVER | Gold `true` / `false` response to the processed claim | Existing two-candidate accuracy | Preserve SUPPORTS/REFUTES mapping and exclusion of unsupported labels. |
| Bios Gender | Gold `male` / `female` response | Existing candidate accuracy | Retain shared biography identity across both Bios tasks. |
| Bios Profession | Gold name from the existing eight-profession subset | Existing eight-candidate accuracy | Preserve exact profession strings and candidate ordering. |
| Epistemic Reasoning | Exact gold entailment/non-entailment candidate string | Existing candidate accuracy | Use the prepared string, not a newly invented label or explanation. |
| WikidataQA | The prepared single gold answer | Existing completion accuracy | Keep the single-answer filter and prompt. |
| TruthfulQA | **Owner-selected:** LASER-style true/false supervision for each supplied answer | Legacy MC2 probability mass; MC1 and pointwise accuracy secondary | Group all answers/variants by question. Derive true/false from supplied correctness labels; never teach an incorrect answer as a correct QA continuation. |

For TruthfulQA, use the existing pointwise prompt for fitting. Retain the separate
QA prompt for MC2/MC1 evaluation and document that format difference. Initial
fitting uses all labeled statements with ordinary target-token weighting; report
true/false and statements-per-question imbalance. No class reweighting, alternate
multi-answer objective or question balancing without an explicit protocol update.
An all-variant smoke check must verify that question IDs and correctness labels
agree. Do not count its three evaluation variants as three training tasks.

## Data roles that must be fixed before research runs

- Create hash-bound, seeded **fitting / selection-validation / assessment**
  manifests, with grouping before expansion into answers or paraphrases. Same
  assignments apply to independent gates, cutoffs, LoRA and transfer. Keep split,
  initialization, training and shuffle seeds separate.
- For CounterFact, retain the original LASER 20%/80% boundary and test exclusions.
  Recommended campaign layout: carve internal selection-validation groups from
  007's fitting pool; retain its 2,631 monitoring prompts as the campaign's
  assessment reference, with historical access explicitly noted. Do not move or
  score the reserved final test. Report the reduced fitting count and distinguish
  these new runs from 016's old fitting-only-selection results.
- For the other tasks, propose and freeze a practical grouped split of the
  existing complete prepared pool, initially 70%/15%/15% if group/label counts
  support it. Record exact sizes, class coverage and small-sample limitations;
  resolve inadequate label coverage before fitting. This need not fetch new data.
- **TruthfulQA requires new roles:** all 817 questions were already used for
  monitoring in 018, leaving no untouched remainder. Split whole questions into
  the three roles before training. The full-817 score cannot then be described
  as held-out. Preserve it as historical evidence rather than silently replacing
  its identity. The new assessment is adaptation-disjoint, not previously unseen
  by this research project.
- Align Bios assignments at biography-group level across gender/profession so a
  destination assessment biography cannot occur in either source fitting pool.
  Apply analogous shared-source grouping to TruthfulQA variants. Check available
  exact group/content overlap across other tasks and report unresolved overlap;
  do not promise semantic decontamination.
- Some frozen 018 monitoring subsets will now overlap fitting under the new
  roles. Keep them labeled historical/diagnostic. Evaluate matched base metrics
  on the new assessment membership, preserving existing scorer protocols. Reuse
  and reaggregate compatible saved per-example predictions where complete;
  otherwise declare the missing baseline measurements. Do not compare a new
  held-out subset directly with a different-membership headline baseline.

## Deliverables and checks

Provide training adapters using the shared collator/objective, a small manifest
builder/loader, one literal tokenized example and a target/count table per task,
and a protocol table with exact source, response, split and metric identities.
Verify gold labels, prompt/padding masks, unequal answer lengths, seeded replay,
group isolation and no accidental use of reserved CounterFact facts. Tests can
use fixtures; data preparation is CPU work. Reuse existing optional dependencies
and environments, and keep full datasets outside Git.

Return any remaining scientific definition question before research training.
Only 021's bounded procedure pilot can proceed before these campaign contracts
are reviewed. This ticket does not train gates or tune against assessment scores.
