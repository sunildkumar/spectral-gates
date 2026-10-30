# 027: Generalize the supervised runner across Qwen3 Base sizes

**Status:** Implementation draft. The bounded actual 0.6B old/new regression
passed for all three methods at executed source `b854bd5`; see
[the source-bound evidence](../experiments/scaling/runner-regression/README.md).
**DO NOT MERGE — required verification failed.** Later tokenizer-provenance,
factor-lifetime and fit-qualification extensions still require independent
review and applicable execution evidence. See [the API and guide](../SCALING.md).
**Dependencies:** Reviewed implementations
and artifacts from 021–025; verify their current PR states and exact heads.

## Question and scope

Support the owner-approved **0.6B → 1.7B → 4B** scaling study through configuration
and verified artifacts, rather than separate trainers. Reuse the existing fitting,
validation, evaluation, queue, checkpoint and PEFT infrastructure. This is a focused
extension for three dense Qwen3 Base checkpoints, not a general experiment framework.
8B remains a possible later extension, outside this campaign.

## Shared implementation

- Define a model specification with checkpoint/revision, tokenizer identity,
  resolved configuration, target manifest and factor references. Discover every
  layer's `gate_proj`, `up_proj` and `down_proj`; validate actual module types,
  shapes, bias handling and complete coverage. Do not hard-code 28 layers,
  84 targets, rank 1,024 or existing parameter counts.
- Use each original matrix's full thin-SVD dimension `min(m, n)`. Keep all original
  singular values/bases frozen. No fixed-rank truncation or transferred bases.
  Preserve independent and cutoff attenuation semantics; explicitly document
  cutoff coordinate/temperature and near-open initialization conventions as rank
  changes, rather than accidentally changing their relative spectral profiles.
- Keep one shared task/collation/loss/selection path for both gates and maintained
  rank-1 PEFT LoRA. Discover adapter counts from resolved modules; match all-MLP
  placement without forcing equal parameter budgets.
- Configuration carries execution precision, microbatch/accumulation, effective
  batch, LR/scheduler, exposure and policy. Keep checkpoint/model/factor/task
  identities in registries and reject cross-model checkpoint loads, stale factors
  and incompatible reused predictions.
- Keep frozen 022 data/group roles and 025 common-transfer membership independent
  of model size. Tokenization and token counts are model-specific: record them,
  audit truncation, and never silently drop examples to make a model fit.
- Extend the existing independent-job queue with model identity and resource
  requirements. One process per allocated GPU; no new remote-execution framework,
  distributed training or agent per GPU.

## Verification and delivery

Meaningful CPU checks must detect shape/orientation errors, incomplete placement,
incorrect spectral dimension, normalization differences and identity mismatches.
Exercise differing layer/width configurations and both gate families plus LoRA.
Retain existing correctness tests rather than rewriting established algorithms.

Run a bounded 0.6B regression against the reviewed implementation: identical
initial outputs/loss/counts, gradients or updates, selection decisions and
checkpoint/reload/resume behavior within the accepted numerical policy. Declare
fixtures and tolerances before checking results; preserve raw discrepancy flags.
Actual larger-model GPU qualification belongs to 028 and independent review to 029.

Deliver maintained configuration examples for all three sizes, a short command
guide and the versioned artifact/API contract needed by 028/030/031/032. Adding 4B
must require configuration and qualified artifacts, not a copied trainer or
size-specific scientific logic. Inspect docstrings and focused PR diffs.

No new research fits, behavioral suite, geometry analysis or automatic launches
are authorized by this implementation ticket. Stack on reviewed published
dependencies if unmerged; record heads and PR bases without merging to unblock.
