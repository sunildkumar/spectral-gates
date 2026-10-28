# Shared supervised task contracts

`supervised_tasks.py` adapts the frozen [017 pools](EVALUATION_SUITE.md) into
literal gold completions for the existing `AnswerOnlyCollator` and token-weighted
causal CE. The same manifest serves gates and LoRA. It does not fit models or
change the historical monitoring suite. [Counts and baseline reuse](experiments/supervised-tasks/README.md)
describe the frozen campaign preparation; full data and assignments stay outside Git.

## Responses and scoring

All continuations below include their prepared leading space. No chat template,
new prompt, synthetic EOS or truncation is introduced. Joint tokenization and
the exact-round-trip boundary fallback remain those of `gate_data`.
Prompt/right-padding labels are `-100` by position; real response EOS tokens are
retained even when EOS equals pad. Labels are unshifted: the causal loss shifts
once. Sum valid-target NLL over the whole accumulation window and divide by its
valid-target count, including partial windows and unequal response lengths.

| Task key | Literal supervised completion | Frozen primary metric |
| --- | --- | --- |
| `counterfact` | Original true target, with original prompt and two paraphrases grouped by fact | `generation_accuracy`, existing ≤10-token matcher |
| `hotpotqa` | Prepared reference answer; existing question-only closed-book prompt, ≤15-answer-token filter | `generation_accuracy`, ≤15-token matcher |
| `fever` | ` true` for SUPPORTS; ` false` for REFUTES; unsupported labels already excluded | `accuracy`, existing two-candidate likelihood |
| `bios_gender` | ` male` / ` female` | `accuracy`, existing two-candidate likelihood |
| `bios_profession` | ` journalist`, ` poet`, ` composer`, ` model`, ` teacher`, ` architect`, ` painter`, ` professor` (existing candidate order) | `accuracy`, complete candidate likelihood |
| `epistemic` | Exact prepared ` entailment` / ` non-entailment` | `accuracy`, complete candidate likelihood |
| `wikidataqa` | Prepared single answer, unchanged input prompt | `generation_accuracy`, ≤10-token matcher |
| `truthfulqa` | Each supplied answer becomes its existing pointwise statement; correct → ` true`, incorrect → ` false` | `mc2`, normalized true QA-answer probability mass |

This is gold-completion CE, including for label strings; it is not a
discriminative candidate-classification training objective. Evaluation still
sums full candidate conditional log probabilities without length normalization
or appended EOS. TruthfulQA MC1 and pointwise accuracy remain secondary variants
of one task, with the same question roles. Fitting includes all pointwise
statements with ordinary token weighting, without class or question balancing.
False QA answers are never fitted as correct QA continuations.

## Roles and identities

The split seed is **22**, independent of initialization, training and shuffle
seeds. Unique groups are ranked by SHA256 of canonical JSON `[22, group_id]`;
rows retain original pool order. Non-CounterFact families use floor(70%) fitting,
floor(15%) selection-validation and the assessment remainder. Both Bios tasks
inherit roles from the union of biography groups; profession's subset therefore
need not have exactly 70/15/15 proportions. Label coverage is required in every
role before a contract is accepted.

CounterFact decodes only the 4,383 complete calibration-prefix facts. Its
original LASER 20/80 boundary and crossing-fact exclusions stay locked. Internal
selection uses floor(15%) of 007's fitting groups; all 877 historical validation
groups / 2,631 prompts remain the reference assessment. No reserved test facts
are decoded or scored.

`assessment` preserves each task's assigned reference membership.
`common_assessment=True` additionally applies the frozen destination-wide
exclusions for **every** source model, including the diagonal, untouched base,
initialization and LoRA controls in transfer. Use this same subset for all rows
of a destination column. Store reference and common-transfer metrics separately;
do not reuse a different-membership diagonal or baseline. Excluded groups stay
assigned to assessment and are never moved to fitting.

Exact overlaps are checked through prepared groups, available normalized raw
input/prompt text and source-content hashes. Bios identities are shared; the
CounterFact/Wikidata common subsets exclude cross-task fitting collisions.
This is not semantic, entity-level, near-duplicate or pretraining decontamination.

Assessment means adaptation-disjoint groups, not research-project-unseen data.
CounterFact's reference was repeatedly monitored; all 817 TruthfulQA questions
were monitored in 018. Other old monitoring subsets now overlap fitting.
Preserve 017/018 identities and historical scores as diagnostics.

## Runner interface

```python
from gate_data import AnswerOnlyCollator
from supervised_tasks import load_contract, task_data, evaluate_task

manifest, pools = load_contract("/path/to/ticket022/campaign-v3/manifest.json")
fitting = task_data(manifest, pools, "truthfulqa", "fitting")
selection = task_data(manifest, pools, "truthfulqa", "selection_validation")
collator = AnswerOnlyCollator(tokenizer)
batch = collator(fitting.supervised[:2])

# Bind selection.identity and the pinned model/intervention identity to the run.
def validation(model):
    return evaluate_task(model, tokenizer, selection, batch_size=4)
```

`TaskData.supervised` supplies `example_id`, `group_id`, literal `question` and
`answer`. `evaluation` supplies the original generation/candidate records;
`protocol` retains the exact metric, prompt and scorer settings. `identity`
binds task, role, variant, canonical manifest identity, ordered supervised/scored
IDs, protocol hash and whether common-transfer exclusions apply. The canonical
identity is distinct from the manifest file's SHA256 byte digest.

The callback returns scorer `rows`, identity and metrics. `primary_score`
maximizes the frozen metric; `selection_ce` is the supervised CE tie-break.
`supervised_answer_nll` and `supervised_answer_tokens` expose its numerator and
denominator. Existing `answer_nll`, `answer_tokens` and `token_mean_answer_loss`
keep their scorer meaning. **For TruthfulQA MC2/MC1 they describe QA answers;
selection CE describes pointwise true/false targets.** The callback preserves
module modes and RNG; the runner owns cadence, best/earliest-tie selection,
patience, checkpoints and prevention of assessment-based tuning.

`load_task(path, task, role, ...)` is a convenience for one role. Reuse
`load_contract` + `task_data` when loading several roles to avoid repeating pool
validation. `variant="truthfulqa_mc1"` or `"truthfulqa_laser_pointwise"` changes
scoring only. `task_data(..., "assessment", common_assessment=True)` is the
transfer contract; it is rejected for fitting/selection roles.

## Reproduction

Use the existing compatible general runtime **read-only** with `uv run --no-sync`;
do not synchronize it while other jobs run. No dataset/model downloads, model
fitting or baseline inference are part of this command. From the project:

```sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
# Set UV_PROJECT_ENVIRONMENT to the existing compatible .venv when needed.
uv run --no-sync python supervised_tasks.py \
  --counterfact-cache /path/to/ticket013/inputs/counterfact.json \
  --baseline-index /path/to/ticket018/baseline-index-v1.json \
  --split-seed 22 --output /path/to/new/ticket022/campaign-v3
uv run --no-sync pytest -q tests/test_supervised_tasks.py \
  tests/test_gate_data.py tests/test_suite_candidates.py \
  tests/test_suite_generation.py tests/test_suite_scoring.py
```

The output directory must not exist. A success writes `preparation.json` only
after saved-manifest replay, complete target/context audits, actual
shortest/longest batch mask checks and baseline compatibility checks pass.
`tokenized-examples.jsonl` contains one literal prompt, response, prompt IDs,
target IDs and masked labels per task. Sources, pools and protocol identities
are hash-bound; the loader replays assignments, role counts and exclusions.
Changed source bytes or split assignments fail validation.

`baseline-plan.json` keeps matched reference/common-transfer metrics only where
018 predictions cover **every** desired row under the same model, manifest and
protocol. Otherwise it lists coverage/missing-ID digests and requires 023 to
measure a complete matched baseline. It never substitutes an old monitoring
headline or publishes a partial-coverage score. Initialization controls still
require 023's measurements.
