# 028: Prepare and qualify Qwen3-1.7B and Qwen3-4B Base

**Status:** In progress; both CPU model/factor preparations and actual source
identity checks passed. GPU numerical, training, task and performance qualification
remain unverified; no campaign launch or merge is authorized. See the
[preparation guide](../SCALING_PREPARATION.md) and
[CPU evidence](../experiments/scaling/preparation/status-v1.json).
**Dependencies:** 027's agreed artifact
contract; final qualification uses its reviewed implementation. Independent audit: 029.

## Preparation

Prepare `Qwen/Qwen3-1.7B-Base` and `Qwen/Qwen3-4B-Base`. Pin actual immutable
revisions and tokenizer/configuration/weight hashes before execution. These are
Base checkpoints, not instruction-tuned, thinking or quantized replacements.

One preparation agent can work alongside the campaign lead once the manifest
interface is agreed. Use its own worktree and separate outputs per model; do not
edit the lead's running source. Download once into shared immutable caches and
reuse them. Compute and save full thin-SVD factors of every original MLP
projection; record ordered targets, dimensions, dtype, algorithm/library versions,
reconstruction errors, checksums, storage and CPU/GPU cost. Do not copy factors
per job or assume singular coordinates align between model sizes.

## Model and execution qualification

- Verify all-open gate reconstruction using actual model outputs and loss, with
  source-repeat, reconstructed-dense and factorized controls. Diagnose valid-token
  discrepancies using the accepted numerical policy. Near-open gate effects are
  intentional controls, not reconstruction errors.
- Verify maintained rank-1 PEFT LoRA zero-update identity, all target counts,
  adapter-only optimizer membership, frozen state, finite learning, and actual
  save/reload/resume. Exercise both gate families too. Reject incomplete or
  unexplained required checks before research launch.
- Smoke all eight task adapters and scorers on fixed fixtures; record groups,
  masking, token counts and truncation. Use bounded actual update fixtures covering
  answer-only fitting and a longer-context or classification task; retain an
  explicit fixture list and expected checks before launching.
- Qualify 3090 and 4090 execution with representative lengths and the longest
  supported batch shape. Measure peak memory, examples/target tokens per second,
  accumulation, padding and validation overhead. Account for backbone, full SVD
  factors, activations and optimizer state, not just trainable parameter count.
- Preserve effective batch 128 and target-token normalization while choosing
  microbatches separately by model/method/GPU. Do not introduce quantization,
  truncate factors, reduce placement or change task data as an OOM workaround.
  If necessary, propose activation checkpointing or other bounded execution fixes
  and requalify their numerics/performance before use.

## Precision bridge

Prefer a common qualified execution precision across the scaling comparison.
The historical 0.6B reference is FP32/eager. If BF16 or a different execution
kernel is needed, predeclare a bounded 0.6B bridge using identical checkpoints,
fixed batches and representative update/selection fixtures for all three methods.
Compare outputs, losses, gradients/updates and selection behavior; audit the
effects against measured scientific deltas, not only an `allclose` result.
Record factor-storage and computation precision separately from execution precision.

The auditor must state what the bridge establishes and what it does not. A short
numerical bridge cannot establish identical full-training outcomes. If precision
could confound the scale conclusion, report it and propose the necessary matched
reruns explicitly; do not silently add a full 0.6B campaign or claim scale alone
explains the difference.

## Acceptance and resource contract

Deliver one qualified immutable model/factor manifest and execution table per
size, reproducible commands, evidence and estimated campaign throughput/storage.
1.7B must pass end to end before its broad queue; 4B preparation can proceed
concurrently. Unsupported configurations remain explicitly unqualified.

Use current owner-approved GPU allocations, occupancy checks and HOST+UUID;
historical availability is not a lease. B1/B2 share the same NFS files. Never
mutate an environment used on either host; use uv and a reviewed compatible
runtime read-only (`--no-sync`), with owner-approved temporary overlays if needed.
Root launches reviewed B1 commands through the working Mac SSH route; do not
repair credentials or create another transport framework. No arbitrary short
wall-time caps; declare work and stop unproductive diagnostics with evidence.
