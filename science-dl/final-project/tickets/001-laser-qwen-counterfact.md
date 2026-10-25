# 001: Reproduce the LASER procedure on Qwen3-0.6B Base

**Status:** Implementation and validation merged; the full calibration search
and selection are complete. Held-out evaluation remains unrun, so this ticket
is not complete. See the [completed run report and results](../experiments/laser/runs/2026-10-24-qwen3-0.6b-counterfact/README.md),
the
[historical smoke report](../experiments/laser/REPORT.md),
[validation follow-up](../experiments/laser/review-fixes/REPORT.md), and
[agreed protocol](../experiments/laser/README.md).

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
fact. Preserve the original ordering and split the first 20% of processed
examples for calibration and the remaining 80% for testing, as instructed by
the owner. Preserve fact IDs and report any paraphrase group crossing the
boundary; do not regroup these examples for this baseline. CounterFact is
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
  Apply one matrix intervention at a time. The owner's follow-up includes all
  three projections at every layer, at retained fractions 0.9, 0.8, 0.6, 0.2,
  0.1, 0.05, and 0.01 (588 interventions). The earlier Table 5/upstream Llama
  mapping searched `gate_proj` and `down_proj` only (392 interventions).
  The [parallel runner](../experiments/laser/PARALLEL.md) implements the current grid
  with one independent process per specified visible GPU, reusing each matrix's
  SVD across ranks. Writing this runner does not authorize launching the full sweep.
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

## Historical smoke-test checkpoint (completed)

Use only physical GPU 0 (24 GB RTX 4090). Run the unchanged model and one
late-layer intervention on the first 32 calibration examples, then report
correctness, runtime, memory, and estimated sweep cost before further evaluation.
Do not evaluate test examples during the smoke test. Use the agreed full reduced
FP32 SVD, reused across ranks. Primary scoring is greedy completion-only normalized
answer matching with at most 10 new tokens; prompt-plus-completion matching is
diagnostic only. Select by calibration accuracy with answer CE as tie-breaker.
Learned-gate fitting data will be decided separately; do not create a 60/20/20 split.

The owner subsequently authorized and started the full calibration search.
The [parallel runner](../experiments/laser/PARALLEL.md) and checked-in run script
record its expanded execution configuration; the GPU-0 smoke restriction above
describes that earlier bounded check. Learned-gate fitting/validation preparation
is now specified separately in [ticket 007](007-reproducible-training-data.md).

## Out of scope

Learned gates, greedy multi-matrix composition, block splitting, other model
sizes, and additional datasets. This ticket creates the first LASER baseline;
execution must follow the owner's separately agreed devices and budget.

## Sources

- [LASER paper](https://arxiv.org/abs/2312.13558), especially Sections 4–5 and Appendix E.
- [Authors' code, reviewed revision](https://github.com/pratyushasharma/laser/tree/d391375b0e49f9ed0133bed38f36570c2d1d2043).
- [CounterFact preprocessing](https://github.com/pratyushasharma/laser/blob/d391375b0e49f9ed0133bed38f36570c2d1d2043/scripts/get_counterfact.py).
- [Qwen3-0.6B Base model card](https://huggingface.co/Qwen/Qwen3-0.6B-Base).
