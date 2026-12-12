# CounterFact split audit

The supervised CounterFact runs have **zero shared prompt IDs and zero shared
fact IDs** between fitting, checkpoint selection, and assessment. Fact-level
grouping kept all three prompt variants together. However, **60 of 2,631
assessment prompts (2.28%)** describe a distinct fact about a subject name
also present in fitting. The same finding covers 81 of 2,631 prompts (3.08%)
when fitting and checkpoint selection are combined.

The assessment was previously used for monitoring. The earlier LASER run
also scored all 2,631 assessment prompts as part of its calibration. Use
“assessment held apart from this supervised run's fitting and checkpoint
selection” when describing these results. The audit distinguishes current
run separation, prior use, and repeated subject names.

## Overlap by executed split

“Cross-fact prompts” counts prompts on the right whose normalized subject name
appears with a different fact ID on the left. “Subject names” counts the unique
matched names across distinct facts. The original release provides subject text
and relation and target identifiers. It has no canonical subject identifier.
Names were Unicode NFC-normalized after casefolding, with whitespace collapsed.
All subjects resolved to nonempty text. Exact text matching can both miss aliases
and conflate people or entities with the same name.

| Source → destination | Destination facts / prompts | Shared prompts | Shared facts | Subject names | Cross-fact prompts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical gate fitting → monitoring | 877 / 2,631 | 0 | 0 | 25 | 81 (3.08%) |
| Supervised fitting → selection | 525 / 1,575 | 0 | 0 | 16 | 51 (3.24%) |
| Supervised fitting → assessment | 877 / 2,631 | 0 | 0 | 18 | 60 (2.28%) |
| Supervised selection → assessment | 877 / 2,631 | 0 | 0 | 10 | 33 (1.25%) |
| Supervised fitting and selection → assessment | 877 / 2,631 | 0 | 0 | 25 | 81 (3.08%) |
| Supervised fitting → common transfer assessment | 874 / 2,622 | 0 | 0 | 18 | 60 (2.29%) |
| LASER calibration → reserved LASER test | 17,536 / 52,606 | 0 | 1 | 378 | 1,863 (3.54%) |

The historical LASER boundary used the first 13,151 ordered prompts. It
placed two variants of case 4383 in calibration and one in reserved test.
The [LASER archive](../laser/runs/2026-10-24-qwen3-0.6b-counterfact/summary.json)
records calibration results and reports no evaluation of that reserved test.
The supervised pool discarded the partial boundary fact and used all 4,383
complete calibration facts. The common transfer assessment removes three
more reference-assessment facts under the original cross-task exclusion
policy. All 2,622 common assessment prompts also appear in historical LASER
calibration.

These are counts of **ID and subject-string overlap between project splits**.
The distinct-fact matches establish that the data were split by fact, rather
than by subject. They do not establish that a paraphrase of the assessment
fact was seen in fitting. The audit does not measure pretraining exposure,
semantic overlap beyond those keys, or performance after dropping subjects.

## Evidence and reproduction

The raw release SHA-256 is
`d017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f`.
The audit verifies its original case/prompt ordering and reconstructs the
exact supervised pool, checking both manifest identities and all ordered
role hashes. It verifies the report and assessment membership bindings for
all nine CounterFact specialist fits at 0.6B, 1.7B, and 4B, plus the three
wider-range fits. It also verifies both joint runs' exact CounterFact assessment
rows and the common membership in all 72 archived CounterFact transfer
destination cells across the three model sizes. The hash-pinned plans verify
which contract bound those runs. Data-membership checks do not certify the
other experimental checks associated with each run.

[Machine-readable evidence](counts.json) contains the counts in both
directions, unresolved coverage, source identities, and report provenance.
[Ticket 040](../../tickets/040-counterfact-executed-split-audit.md) defines
the scope. Reproduce on a CPU host with read access to the shared archive,
from the repository root:

```sh
archive=/millcreek/home/sunil/nyu-artifacts/science-dl
inputs=$(mktemp -d)
ln -s "$archive/ticket013/inputs/counterfact.json" "$inputs/counterfact.json"
for name in manifest.json counterfact-source.json counterfact-calibration.jsonl; do
  ln -s "$archive/ticket022/campaign-v3/$name" "$inputs/$name"
done
ln -s "$archive/ticket023/plan-v2.json" "$inputs/gate-plan.json"
ln -s "$archive/ticket024/execution-v1/fits-seven-v1/plan.json" "$inputs/lora-plan.json"
uv run --no-project python science-dl/final-project/experiments/counterfact-split-audit/audit.py \
  "$inputs" "$archive" > "$inputs/counts.json"
cmp "$inputs/counts.json" science-dl/final-project/experiments/counterfact-split-audit/counts.json
```
