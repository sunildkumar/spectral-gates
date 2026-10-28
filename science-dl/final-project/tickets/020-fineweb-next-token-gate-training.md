# 020: Train spectral gates on FineWeb and measure downstream transfer

**Status:** All requested runs and comparisons complete and verified; awaiting
owner review, unmerged. The
[fresh 0.5 initialization comparison](../experiments/fineweb-next-token/INITIALIZATION.md)
selects step 956: CE **3.313455959**, macro **40.812504431**. It learns continuous
attenuation (mean 0.748807), with no gates below 0.01. It underperforms the 0.99
start at matched exposure; this negative result passes the scientific checks.
Online/local metric equality and all raw, exposure, optimizer and reload audits
pass. GPU 0 is released and monitoring is stopped.
See the [paired figures and results](../experiments/fineweb-next-token/initialization-comparison/README.md).

The independent continuation completes the existing first pass and selects step 956:
CE **3.052758077**, macro **47.747731981** (**+0.088289 points** over step 400).
All 61,133 chunks / 22,284,357 targets are consumed once, including the final
13-chunk / 4,751-target window. Resume, optimizer/scheduler, raw-result,
selected-reload and immutable-parent audits pass. GPU 0 is released.
See the [separate continuation report](../experiments/fineweb-next-token/CONTINUATION.md).

Both original LM-selected formulations
improve the measured LM validation CE and frozen macro score. Independent selects
step 400: CE **3.053203555**, macro **47.659442663** (**+0.701199 points**).
Cutoff selects step 200: CE **3.060466834**, macro **47.198324567**
(**+0.240081 points**). Runs stop at 400/300 under the declared LM patience rule.
The original runs and the continuation have released their GPU allocations.
See the [report, regressions and limits](../experiments/fineweb-next-token/README.md).
**Dependencies:** Reviewed 016 and 017–019. Execution retains exact 019 head
`fad2645c3ae81bb2a4ee6eb6af64707c3e14872e` as provenance. The PR integrates
current 019 head `8e32093f530d6c905d83f0530e8098a37fb171f4`; its update
only clarifies merged baseline provenance and leaves runtime code unchanged.
The [runner guide](../FINEWEB_GATE_TRAINING.md) defines the objective, factor
references, LM-only selection and resume behavior. Initial/selected/final
comparisons, frozen-state and reload/resume checks, exact coverage and
independent artifact audits pass for both formulations; raw numerical flags
and their accepted roundoff controls remain retained.

## Question

Can gates trained using ordinary next-token prediction on generic text improve
held-out language modeling and average downstream evaluation performance without
task-specific labels or downstream-based checkpoint selection?

## Training protocol

- Use the pinned Qwen3-0.6B Base, all MLP targets and saved original factors from
  016. Train independent gates and cutoffs separately, starting fresh from the
  reviewed near-open initializations and versioned cutoff mapping, not the
  CounterFact-trained gate values. Freeze backbone, biases and factors.
- Use 017's pinned FineWeb training sample, document-disjoint LM validation and
  plain-text batching. Ordinary causal CE covers **all valid next-token targets**,
  not only answer spans. Exclude padding and invalid first/boundary positions as
  specified by the packing protocol. Shift exactly once. Normalize gradients by
  valid target tokens across the entire accumulation window, including partial
  windows. No teacher targets, supervised task mixture, regularization or RL.
- Reuse the shared Trainer and target-list workflow. Implement/verify a reusable
  next-token objective instead of forcing text through the answer-only collator.
  Check loss/counts against direct causal-CE calculations on short CPU examples,
  including unequal lengths, padding/EOS and accumulated versus unsplit updates.
- Before research execution, declare training documents/tokens, context length,
  effective token batch, microbatch/accumulation, LR/scheduler, seeds, initial
  step/token horizon and evaluation cadence, informed by a memory/throughput
  smoke check. Treat LR 0.3 from short answer supervision as a starting candidate,
  not an already validated LM setting. Any pilot adjustments use training/LM
  validation evidence only, within a declared plan; no downstream tuning sweep.
- Use LM validation CE to select the checkpoint and define practical stopping
  before training. Do not inherit 016's fitting-loss selection silently. Specify
  ties, relative-improvement window and handling of worsening validation loss.
  Report token exposure/epochs and justified extensions; no arbitrary GPU-hour cap.

## Evaluation and reporting

- Use 019 for per-task/aggregate downstream scores and document-disjoint LM CE
  through training. Baseline is the unchanged model from 018 with identical
  data/protocols. Evaluate initial, LM-selected and final checkpoints; report any
  downstream peak descriptively without substituting it for the selected model.
- Separate two outcomes: improvement on LM validation and improvement on the
  frozen macro downstream score. One does not establish the other. Retain all
  per-task scores/regressions, uncertainty/seed limitations and historical task
  access caveats. Finite data overlap checks cannot prove pretraining purity.
- Report learning and evaluation curves, initial/selected/final gate profiles,
  cost, tokens, throughput, peak VRAM, W&B references, exact factors/config/source
  identities and persistent artifact paths. Keep numeric evidence compact and
  complete; no raw corpus or large checkpoints in Git.

## Required verification and completion

Verify correct causal objective, document separation, exact target coverage,
gate-only optimization, finite learning signals, frozen-state integrity and
save/reload/resume for both formulations. Apply the accepted numerical-roundoff
policy. Limit duplicate factor copies using the existing checkpoint design and
monitor disk use without deleting prior experiments or other users' files.

Compare LM-selected results with the frozen baseline suite. A verified null or
negative transfer result completes the scientific experiment; implementation or
evaluation failures remain blockers. Do not change task membership, weights or
scoring to improve the headline. Review before further scaling. Reserved tests,
new data mixtures/model sizes and task-supervised warm starts require separate
owner decisions. Creating these tickets launches no training or GPU allocation.
