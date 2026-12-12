# Independent scaling training audit requirements

Audit scope: tickets 027–032, eight frozen task settings, independent gates,
cutoff gates and maintained rank-one PEFT LoRA, at 1.7B and 4B. This document
predeclares review gates before new qualification or campaign measurements.
Reference implementation: merged `305b2318f8255cb8fa0126e8771cf1e151cf4029`.
No new GPU work is authorized by this document.

## Evidence contract

Every submission must identify executed source commit and snapshot hashes,
command, runtime/package versions, model/tokenizer immutable revisions and file
hashes, factor manifest/hash, semantic row/group membership and tokenization
identity, seeds, precision/kernel, host/GPU UUID, configuration and unique output
directory. Link actual raw batches, metrics and checkpoints on NFS. Do not copy
prompts to external trackers. Preserve failures and raw tolerance flags.

Verdicts are **accepted**, **accepted with stated limitation**, or **blocking**,
with expected/observed behavior, evidence and next action. Missing required
evidence is unverified and blocks its dependent launch. A correct no-gain fit
can pass; a positive score is not a requirement.

## Gate 1: shared implementation and 0.6B regression

1. Exercise at least two differing layer/hidden/intermediate configurations,
   including rectangular down projections. Discover exactly three dense MLP
   projections per actual layer; retain every `min(out,in)` singular component.
   Reject omitted/duplicate targets, invalid orientation, bias mishandling,
   stale factors and cross-model checkpoints/prediction reuse.
   Cutoff uses the existing one-based absolute component coordinate
   `sigmoid((c-i)/T)`. Preserve its fractional-rank profile with
   `T=32*r/1024`, `c_initial=r+T*logit(.99)` and
   `C=r+2*T*logit(.99)`; record `T` and `T/r`.
   Compare corresponding normalized positions, not identical integer indices
   across ranks. Rank 1024 must reproduce the historical configuration.
2. Use the same answer-only collator, target-token objective and selection path
   for all three methods. Unequal answer lengths, padding/EOS, partial final
   windows and epoch boundaries must agree with direct shifted-label CE.
   Compare accumulated and unsplit gradients/updates, not just logged losses.
3. Freeze old/new 0.6B source, initialization, checkpoint, fixed rows and batches
   before comparison. Cover all three methods: initial logits/loss/counts,
   finite gradients and real updates, selected/final states, selected reload
   and interrupted versus uninterrupted resume. Synthetic CPU checks are useful
   but do not substitute for the bounded actual 0.6B regression.
4. Retain existing CPU test tolerances. For FP32 accumulated gradients use the
   existing `rtol=1e-4, atol=1e-6` fixture threshold; selected primary/CE reload
   and actual next-update/optimizer replay retain the existing absolute `1e-6`
   checks. Require exact identities, row/order/counts, discrete selection and
   patience decisions. Preserve exact-equality tests where already present.
   New real-model output comparisons must declare tolerances before results;
   retain strict discrepancies and diagnose with numerical controls.
5. Verify step-zero validation, quarter-epoch cadence, half-epoch grace,
   meaningful primary gain strictly greater than 0.001 and three-quarter-epoch
   exposure patience, subject to documented optimizer-window rounding.
   CE ties select checkpoints without resetting primary patience; exact ties
   retain the earliest step. Include flat scores and subthreshold gains.
6. Resume must preserve adapter state, optimizer moments/step, scheduler, RNG,
   sampler epoch/cursor, cumulative examples/input/target tokens, selection,
   primary-score anchor and complete portable metric history. Exercise a save
   between validation events and relocation without the original output tree.
   Final validation must precede final checkpoint publication.

## Gate 2: each model's qualification

Predeclare explicit fixed fixture IDs and checks before GPU launches. Smoke all
eight task adapters/scorers, including TruthfulQA pointwise fitting versus MC2
selection, classification label scoring, answer masking, groups and truncation.
Actual bounded update fixtures must include answer-only QA and a longer-context
or classification setting for each method. Archive raw shape/length/count
aggregates and validation rows, not only a boolean qualification summary.

For each model and execution configuration require:

- Source-repeat, reconstructed-dense versus source, and factorized versus dense
  controls using actual valid-token outputs, loss and predictions. All-open
  reconstruction and intentional near-open attenuation are distinct controls.
  Explain roundoff with these measurements; aggregate weight error alone does
  not establish harmlessness.
- LoRA zero-update identity, all discovered targets and exact trainable counts.
  Every intended trainable tensor must receive finite gradients. Zero A
  gradients on the initial LoRA step are expected because B starts at zero;
  require subsequent A learning and actual B updates on the declared fixture.
  Gates must show real updates without detached graphs or saturation hiding
  a failure. No universal nonzero-gradient requirement at every later step.
- Adapter-only optimizer membership and exact frozen backbone/factor integrity
  before/after updates, selected reload and resumed update; reject nonfinite
  loss/gradients/parameters. Compare replay state and cumulative exposure.
- Separate factor storage/computation precision from backbone/activation
  execution precision. FP32/eager remains the reference, not an assumption
  that every larger model configuration is qualified.

If execution changes to BF16 or another kernel, predeclare a bounded matched
0.6B bridge for all three methods using identical checkpoint/batches, outputs,
losses, gradients/updates and selection fixtures. Retain actual discrepancies
and compare their size with scientific deltas. Short fixtures cannot prove
identical full-training outcomes; disclose precision/runtime confounding.
Propose matched reruns explicitly if needed, without silently adding fits.

## Gate 3: pilots, frozen full-fit plans and efficiency

Before broad launch at either size, archive exact task/method LR candidates
(at most three, each at most 0.5 fit epoch), fixed initialization/seed, scheduler,
deterministic ranking/ties and restart-fresh rule. Selection uses fitting and
selection validation only. Preserve losing/flat pilots and all pilot costs.

Each full-fit job must preserve effective batch 128, target-token normalization,
four-fit-epoch ceiling and the reviewed validation policy. Declare hardware,
microbatch, accumulation, longest supported shape, actual trainable count and
factor references. Keep semantic examples unchanged across model sizes.

Efficiency acceptance requires a measured sensible choice, not peak utilization:

- Compare feasible microbatches on the same model/method/hardware and fixed
  representative plus longest supported shapes, with explicit accumulation.
  Record peak allocated/reserved memory, examples/sec, useful target tokens/sec,
  actual/padded input tokens and padding fraction. Explain chosen configuration.
- Separate update timing from validation/checkpoint/reload time and report
  end-to-end throughput too. Existing cumulative trainer token rates include
  overhead and cannot alone establish kernel or microbatch efficiency.
- Report 3090/4090 separately with host+UUID, runtime and shape. Explain full-rank
  factor/activation/backbone/optimizer memory and storage forecasts. Different
  GPUs' speeds alone do not establish inefficient training.
- Record validation/checkpoint share and queue idle time from available launch
  evidence. Investigate material unexplained overhead; no production monitoring,
  new kernels or invented utilization/wall-time threshold is required.

## Gate 4: first full fits and continuing coverage

Before expanding each method's queue at each size, review its first completed
full fit: raw initialization/fitting/selection curves; selected/final steps and
exposure; stopping reason; significant-gain/patience arithmetic; target/data
coverage; finite gradients/actual updates/frozen state; selected reload and
resumed state. Use fitting/selection evidence to diagnose flat results:
detachment, masking/scoring errors, zero updates, saturation or unsuitable LR.
Do not demand a gain, widen pilots or tune on assessment.

Maintain a 48-row coverage ledger (2 sizes × 8 tasks × 3 methods), with explicit
pending rows until evidence exists. Review new anomalies rather than repeatedly
polling unchanged logs. Final acceptance requires every row's correctness,
selection/convergence and efficiency limitations, and preserved failed attempts.
Single-seed validation stopping does not establish global convergence.

For 032 verify raw arithmetic and identities, base versus near-open subtraction,
step-zero selections, eight-column completeness, one TruthfulQA MC2 macro
weight, Bios/group caveats and no reserved CounterFact final-test use.
Rank-one placement matching does not imply equal parameters/FLOPs; precision,
pretraining and architecture differences limit causal scale claims.
