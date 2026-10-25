# 007: Reproducible data splits and answer-only batches

**Status:** Complete; implementation and validation merged. **Dependencies:** Existing CounterFact preprocessing from 001.

Implementation, exact partition sizes, API examples, and validation are recorded
in the [data handoff](../experiments/gates/README.md).

## Goal

Give every compared method the same identifiable data partitions and implement
correct answer-only batches for gate training. Keep data splitting independent
of gate formulation, training seed, batch size, and method execution order.

## Scope

- Preserve ticket 001's original ordered 20% calibration / 80% test split.
  Define learned-gate fitting/validation partitions inside the non-test portion;
  do not move examples into or out of the existing baseline test partition.
- Group original prompts and paraphrases by fact before assigning new
  fitting/validation partitions. Exclude any fact represented in the baseline
  test partition from gate fitting/validation, including boundary-crossing facts.
  Record exclusions rather than silently rewriting the baseline.
- Require an explicit split seed and partition sizes/fractions. Save a versioned
  manifest with dataset revision/content digest, preprocessing version, ordered
  example/fact IDs, assignments, exclusions, and split settings.
- Persist the actual assignments, not just a seed. All compared methods load the
  same manifest and reject mismatched dataset contents. Keep split seed separate
  from training initialization and dataloader shuffle seeds.
- Preserve the existing raw-prompt and true-answer formatting/token-boundary
  handling. Collate `input_ids`, `attention_mask`, and labels with prompt and
  padding positions set to `-100`; retain all answer tokens as targets.
- Select and save a fixed 16–32-example fitting subset for ticket 011. Document
  truncation limits; never silently truncate away the answer.

## Completion criteria

- Repeated construction with identical inputs/settings reproduces assignments.
  Changing training seeds or method order does not change those assignments.
  Assertions detect fact overlap and attempted use of test facts for fitting.
- Inspectable examples cover multi-token answers, token-boundary fallbacks,
  variable-length padding, and sequence-limit handling.
- Batched answer loss agrees with direct answer-token calculations, including
  unequal answer lengths and shifted causal labels.
- Document the chosen fitting/validation sizes before research runs. Small
  fixture tests require no model or dataset downloads.

## Comparison limits and handoff

The existing LASER search selected interventions using its whole calibration
partition. Record that information access when comparing against learned gates;
the new validation subset is not independent of the historical LASER selection.
Ticket 009 may rescore saved calibration predictions on shared subsets, but
must not relabel the historical selection as validation-independent. Keep this
explanation in the handoff documentation and comparison reports, rather than
embedding explanatory prose in the data manifest.

Ticket 010 additionally needs document-grouped FineWeb sampling manifests; share
the small manifest/seed conventions without forcing plain text through the
CounterFact answer-only interface.

## Out of scope

Changing the historical LASER split, creating new benchmarks, downloading
FineWeb in this ticket, and choosing splits based on downstream performance.
