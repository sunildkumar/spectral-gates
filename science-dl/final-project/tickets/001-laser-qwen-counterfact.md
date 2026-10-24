# 001: Reproduce the LASER procedure on Qwen3-0.6B Base

**Status:** Draft; high-level scope, to be refined before execution.

## Goal

Extend the authors' LASER code to Qwen3-0.6B Base and determine whether a
single-matrix rank reduction improves held-out CounterFact performance over the
unchanged model. This reproduces the procedure on a new model; matching the
original GPT-J scores or obtaining a gain is not a completion requirement.

## Recommended first dataset

Use **CounterFact**, the original paper's main analysis setting. Its factual
completion prompts give a direct connection to LASER and a concrete starting
point for later gate comparisons. Use the original true factual targets, not the
counterfactual replacement targets supplied for model-editing experiments.

The authors' preprocessing produces an original prompt and two paraphrases per
fact. Keep these related prompts together when partitioning data. CounterFact is
a starting benchmark, not a commitment to a factuality-only research direction.

## Scope

- Use `Qwen/Qwen3-0.6B-Base`; record the exact checkpoint and tokenizer revisions.
- Copy the full original LASER source tree into
  `science-dl/final-project/vendor/laser/` as ordinary tracked files, including
  its README, dependency declarations, scripts, and license. Do not cherry-pick
  only the functions needed for Qwen. Exclude Git metadata (`.git`); do not create
  a nested repository, submodule, or external-checkout dependency.
- Record the upstream URL and exact commit in a provenance file alongside the
  copied code. Preserve upstream attribution and license notices, then document
  local modifications as the Qwen port is developed. Adapt this copied
  implementation rather than building a new training framework.
- Map Qwen's MLP projections (`gate_proj`, `up_proj`, and `down_proj`) explicitly.
  Apply one matrix intervention at a time; decide the layer/projection search
  scope and retained-rank candidates before the full evaluation.
- Evaluate the unchanged model and candidate truncations with the same prompts
  and scoring. Select the intervention using calibration data; report its result
  on an untouched test partition. Record the split policy and example IDs.
- Handle multi-token answers under Qwen's tokenizer. Do not silently inherit
  GPT-J-specific single-token assumptions or drop incompatible examples.
- Keep the data preparation and evaluation code small, readable, and reusable
  for the learned-gate experiment. Avoid infrastructure for hypothetical runs.

## Completion criteria

- The full upstream source tree is present as ordinary files in the NYU
  repository, with its license and recorded revision; a normal clone requires
  no submodule initialization or separate LASER checkout.
- A documented command reproduces the baseline, rank sweep, and selected result.
- Sanity checks verify matrix targeting, numerical reconstruction, and that each
  candidate starts from the unchanged model rather than accumulating edits.
- Results include calibration scores by candidate, the selected configuration,
  held-out baseline/intervention accuracy, and answer cross-entropy loss.
- Record hardware, software versions, numerical precision, SVD method/seed, and
  adaptation/evaluation timing. Save per-example results and configurations.
- A short report states whether LASER helps, by how much, and any departures
  from the authors' preprocessing, scoring, split, or decomposition procedure.

## Decisions to refine next

Calibration/test sizes, grouping and ordering policy, initial smoke-test budget,
matrix search scope, rank grid, generation/scoring rules, and execution hardware.
Plan the split so a later learned-gate comparison can reserve fitting and
validation data without consuming the test partition.

## Out of scope

Learned gates, greedy multi-matrix composition, block splitting, other model
sizes, and additional datasets. This ticket creates the first LASER baseline;
it does not authorize a large unattended sweep.

## Sources

- [LASER paper](https://arxiv.org/abs/2312.13558), especially Sections 4–5 and Appendix E.
- [Authors' code, reviewed revision](https://github.com/pratyushasharma/laser/tree/d391375b0e49f9ed0133bed38f36570c2d1d2043).
- [CounterFact preprocessing](https://github.com/pratyushasharma/laser/blob/d391375b0e49f9ed0133bed38f36570c2d1d2043/scripts/get_counterfact.py).
- [Qwen3-0.6B Base model card](https://huggingface.co/Qwen/Qwen3-0.6B-Base).
