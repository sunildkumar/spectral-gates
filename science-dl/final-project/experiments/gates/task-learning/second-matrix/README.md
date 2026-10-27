# CounterFact learning at layer 27 up_proj

Independent spectral gates improve validation accuracy to **729/2631
(27.71%)**, versus **571/2631 (21.70%)** for same-matrix LASER80 and
**681/2631 (25.88%)** for ticket 011's layer-26 independent gates.
The learned cutoff reduces answer loss but reaches only **523/2631
(19.88%)**, below LASER80's accuracy. Both formulations optimize fitting
loss with verified frozen state and reproducible selected checkpoints.

Validation facts are excluded from gate fitting but were included in the
historical LASER matrix-selection calibration pool. These are descriptive
comparisons on that reused partition, not an untouched confirmation.
The reserved final test remains unscored.

## Matched behavioral comparison

The first four rows are fresh evaluations on identical 10,518 fitting and
2,631 validation prompts, using the same pinned model, FP32/eager runtime,
answer-only loss and greedy scorer. The last two rows retain ticket 011's
historical measurements for context; matrix and training cost differ.

| Intervention | Matrix | Fitting CE | Fitting accuracy | Validation CE | Validation correct (accuracy) |
| --- | --- | ---: | ---: | ---: | ---: |
| Base | — | 6.349215 | 20.30% | 6.573466 | 480 (18.24%) |
| LASER80, hard rank 819 | Layer 27 up_proj | 6.304569 | 23.96% | 6.543387 | 571 (21.70%) |
| Independent gates | Layer 27 up_proj | **4.968766** | **29.57%** | **5.184619** | **729 (27.71%)** |
| Learned cutoff | Layer 27 up_proj | 6.300584 | 21.88% | 6.529860 | 523 (19.88%) |
| Independent, ticket 011 | Layer 26 down_proj | 5.332181 | 27.14% | 5.571027 | 681 (25.88%) |
| Cutoff, ticket 011 | Layer 26 down_proj | 6.069935 | Not measured | 6.275024 | 501 (19.04%) |

Independent gates gain 158 validation answers over LASER80 and 48 over the
layer-26 independent result. The cutoff's lower CE than LASER80 does not
translate into higher generation accuracy. This distinguishes optimization
success from the downstream accuracy hypothesis.

![Matched answer loss and generation accuracy](comparison.png)

[Exact comparison](comparison.json) · [Reference scores and metadata](references.json) ·
[Layer-26 study](../independent-full/README.md)

## Fitting, selection and stopping

Both runs use `Qwen/Qwen3-0.6B-Base` at revision
`da87bfb608c14b7cf20ba1ce41287e8de496c0cd`, zero-based layer 27 `up_proj`,
and one saved original, unscaled FP32 reduced CUDA `gesvd` basis of rank
1,024. Factors and backbone remain frozen. Independent gates start at 0.9;
the cutoff starts at 922.5 with temperature 32. Adam LR 0.3, cosine decay,
effective batch up to 128 and initialization/training/shuffle seeds
11/13/17 match the established full-fitting recipe. There is no regularization.
These seeds serve different roles in one run, not three replications.

Full-fitting CE measures all 10,662 answer tokens at step zero and every 100
updates. Checkpoints are selected by fitting CE alone, with earliest selection
on exact ties. Starting at step 300, a gain below 0.0001 in best CE over three
measurement intervals triggers a plateau stop. Each run starts with a
1,000-update budget and no wall-clock cap. Validation is scored only after
the learned checkpoint has been selected and reloaded; it makes no training
decision.

Independent CE falls from **6.671666715** to **4.968765784**, selecting
step 1,000, which is also the final checkpoint. The three-interval improvement
at the budget endpoint is 0.000118178, so the raw stop reason is
`update_budget`, not a plateau-rule pass. The final 100 updates improve CE by
only 0.000002537, below the practical improvement threshold and the measured
reconstruction effect. No extension is run: the initial recipe demonstrates
clear learning with negligible late progress. The decayed schedule and this
endpoint do not establish a global optimum or exclude gains from another
schedule.

Cutoff CE falls from **6.344620455** to **6.300583749**, selecting
step 200 with cutoff **1015.426758**. Training stops on the fitting plateau
rule after 500 updates; final CE is **6.300716927**. Its selected checkpoint,
not the final state, is scored. This run spends 500 updates despite selecting
step 200; ticket 011's cutoff spent 200 updates under a different stopping
goal. Equal compute is not claimed.

![Full-fitting curves with separate late-stage scales](learning.png)

The middle and right panels use distinct vertical scales to show each
formulation's late behavior. All points use fitting data.

The selected independent gates range from 0.000270 to 0.999977, with mean
0.586417, and suppress components throughout the spectrum. The selected cutoff
has mean gate 0.973596 and minimum 0.433419. Its continuous location is not a
hard retained rank. Neither learned formulation is hardened; soft gate mass
does not establish reduced algebraic rank or identify semantic components.

![All independent component values and the smooth cutoff](gate-profiles.png)

The independent panel shows all 1,024 values individually, without band
averaging. Singular-component positions are one-based; transformer layer
numbers are zero-based.

[Independent report](independent/report.json) ·
[Cutoff report](cutoff/report.json) · [Protocol and commands](../FULL_FITTING.md)

## Verification and numerical fidelity

All [final integrity checks](verification.json) pass. Both formulations receive
finite gradients and gate updates; full fitting coverage, frozen factors and
backbone, exact initial/selected/final checkpoint tensors, complete resumable
checkpoints, fitting-only selection and source identities are verified.
Reloading each selected checkpoint reproduces its recorded fitting CE exactly.
The shared scorer differs from the full-fitting batch calculation by only
`9.02e-8` nats/token for independent gates and `6.55e-8` for cutoff.
See the [independent](independent/assessment.json) and
[cutoff](cutoff/assessment.json) assessments.

All-open reconstruction retains strict elementwise failures for both
formulations: source/dense and source/factorized logits fail on 24/24 fitting
diagnostics, and factorized/dense logits fail on 17/24. Source repeat is exact.
Relative weight error is `5.39049e-6`; maximum relative logit errors are
`2.80704e-5` for dense/source, `3.03217e-5` for factorized/source, and
`5.99287e-6` for factorized/dense. Maximum per-example answer-CE change is
`2.19345e-5` nats/token, and all 24 greedy completions remain unchanged.
Both formulations share identical original factors and preserve frozen state.

These controls support ordinary FP32 SVD/reassociation roundoff under the
[numerical-fidelity policy](../../../../AGENTS.md#numerical-fidelity-allows-documented-roundoff).
The preliminary verifier's strict rejection is retained in raw evidence and
the committed archive. The separate [scientific acceptance](numerical-acceptance.json)
accepts the documented metric effect; it neither changes raw flags nor
substitutes a higher-precision production basis. This is not bitwise equality
or a universal error bound for learned interventions.

[Fidelity summary](fidelity.json) · [Complete scalar case records](fidelity-cases.jsonl) ·
[Lossless archive checks and hashes](archive-fidelity.json)

The final CPU suite passes **280 tests and 11 subtests**; configured Ruff
checks/formatting pass across 69 files. All three PNG figures were visually
inspected; each companion PDF has one page. [Validation evidence](validation.json)
records commands, hashes and the preserved reporting source.

## Compute and durable artifacts

Independent training presents 126,728 examples, 2,144,749 input tokens and
128,463 answer tokens in 1,000 updates. Training plus periodic fitting
measurements/checkpointing takes 1,128.81 seconds; including selected-checkpoint
replay and fitting/validation scoring, the process takes 1,441.30 seconds.
Cutoff presents 63,364 examples, 1,072,245 input tokens and 64,230 answer tokens
in 500 updates: 580.03 seconds through training and 893.31 seconds including
post-selection scoring. Both peak near 3.990 GiB allocated and 9.428 GiB
reserved by PyTorch.

Fidelity takes 89.78 seconds and common references 548.52 seconds. Summed
measured GPU-process wall time is **2,972.91 seconds (49.55 minutes)**; jobs
overlap across the two RTX 4090s, so this is not elapsed wall time or CUDA
kernel time. Independent uses physical GPU 0 and cutoff physical GPU 1.
Both GPUs are released.

Large artifacts live at
`/millcreek/home/sunil/nyu-artifacts/science-dl/ticket013`.
[The artifact index](artifacts.json) records exact paths, checkpoint/factor
hashes, source/config identities, and durable offline model/data inputs.
Initial, selected and final gate checkpoints and per-100-step resumable
checkpoints remain outside Git, as do exact prompts, token arrays and raw
predictions. Ticket 011's selected checkpoints are also preserved there; its
best and evaluated-final cutoff states are tensor-identical.

Tickets 014/015 can reuse these exact artifacts without retraining.
Composition and joint training are not performed here. This remains one
checkpoint, split and training/shuffle seed configuration, with no final-test
or statistical-significance claim.
