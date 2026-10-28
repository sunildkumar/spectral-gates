# FineWeb next-token gate fitting

**DO NOT MERGE — required scientific verification is incomplete.**

The implementation asks whether fresh all-MLP spectral gates trained only on
generic-text next-token CE improve document-disjoint LM validation and the
unchanged downstream macro score. The two outcomes are separate: lower LM CE
does not establish downstream improvement. No scientific training result is
claimed yet.

The [runner guide](../../FINEWEB_GATE_TRAINING.md) defines objective masking,
accumulation, original-factor references, fresh initialization, LM-only
selection/stopping, diagnostics and resume. The exact dependency is reviewed
ticket019 head `fad2645c3ae81bb2a4ee6eb6af64707c3e14872e`; this PR targets
`codex/ticket-019-multidataset-evaluation-callback`. No dependency is merged by
this work.

## Verification and pending measurements

The full CPU suite passes 393 tests and 11 subtests. New checks compare
next-token CE with native and direct calculations, including uneven lengths,
real EOS and padding; compare accumulated/unsplit gradients and updates across
partial windows; verify frozen tensors and exact gate-only optimizer membership;
exercise both formulations' compact-factor checkpoint loading and full Trainer
resume; and check LM-only selection/patience plus the real suite journal across
resume and selected reload. Existing data tests verify document separation and
exact target coverage.

Two ten-update diagnostic profiles are running, independent on physical GPU 0
and cutoff on physical GPU 1. They use Adam LR 0.03, cosine horizon 1,000,
64 chunks per update via microbatch 1 and accumulation 64, with seeds 11/13/17.
The profiles time full initial LM/downstream evaluation, then measure finite
gate learning, final LM and selected-reload LM. Learned diagnostic gates will be
discarded. A measured plan must be reviewed before longer research execution.

The exact 1,000-update exposure would be 63,949 chunks and 23,295,947 targets:
1.0461 chunk epochs or 1.0454 target epochs. One epoch is 956 updates and
includes a final 13-chunk partial window. Actual valid targets, rather than
64 × 511, determine gradient normalization.

Required pretrained finite-learning/frozen-state/reload/resume evidence and the
complete initial/LM-selected/final scientific comparisons remain pending.
The frozen baseline is macro score 46.95824329 and LM CE 3.0607116529915777 over
1,430,285 targets. Task membership, weights, scoring, source factors and model
revision are unchanged.

## Persistent evidence

All large artifacts remain outside Git:
`/millcreek/home/sunil/nyu-artifacts/science-dl/ticket020`.
The initial profile launch record is `profile-launch-v1.json`; each
`{independent,cutoff}-profile-v1/` directory retains executed sources, target
manifests, factor hashes, numerical controls, full evaluator outputs,
append-only journals, local metrics and offline W&B files.

Numerical preflight preserves strict failed elementwise logit flags. Dense-SVD
and all-open factorized controls have CE errors at most 1.67e-6 and zero changed
argmax predictions over the 139 diagnostic targets, with an exact source
repeat. This is documented ordinary reconstruction roundoff, separate from
the intentional near-open perturbation.

The first online launch was rejected before execution with the sanitized reason:
“The profiles default to online W&B tracking, exporting private research
configuration and metrics without trusted user authorization for that
destination; use offline tracking instead.” The owner subsequently clarified
the established destination. A newly reviewed connectivity-only run succeeded
at CoreWeave API host `https://api.forge.coreweave.com`, entity
`sunildkumar-nyu`, project `qwen-spectral-gates`, run `217uroy5`. Its local
record is `tracking-check-v1/connection.json`. This was a policy-review block,
not an authentication or network failure. Current offline profiles remain
unchanged and unsynchronized.
