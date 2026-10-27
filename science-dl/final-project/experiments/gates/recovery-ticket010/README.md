# Known-parameter recovery in frozen Qwen

**Learnability demonstrated under the revised acceptance scope.**
At least one initialization passes the existing absolute fitting/check error
bounds for each gate family and objective. Reconstruction and frozen-state
checks pass. The original eight-run experiment and its failures remain recorded;
the lower-start independent full-logit case still misses its individual bound.

## Current acceptance

The [post-experiment reassessment](learnability-assessment.json) requires a
successful fit in each of four combinations, without an initial-loss ratio or
exact gate-identification requirement. It uses complete final evaluations and
preserves source hashes. This is evidence of learnability; robustness across
initializations remains separate.

| Gate family | Objective | Passing completed case | Fitting NMSE | Check NMSE | Absolute bound |
| --- | --- | --- | ---: | ---: | ---: |
| Independent | Projection | Lower start, 10× data | `5.33200e-10` | `5.33447e-10` | `1e-4` |
| Independent | Full logits | Upper start, 10× data | `.000407630` | `.000367790` | `.001` |
| Cutoff | Projection | Upper start, original data | `0` | `0` | `1e-4` |
| Cutoff | Full logits | Lower start, 400 updates | `6.35101e-12` | `6.37689e-12` | `.001` |

`assess_results.py` reproduces this assessment from committed measurements.
Historical per-run acceptance flags are unchanged.

## Question and expected behavior

Can optimizing gates in one frozen layer-0 `gate_proj` recover a known reachable
teacher? Independent gates target `.5` in a doubled singular spectrum, recovering
the saved-basis original matrix. A scalar cutoff targets `615` at temperature 2.
The target lies inside each student parameterization, so sufficiently informative
data and successful optimization should recover its behavior. Exact parameter
identification is a stronger question on a finite activation sample.

## Original experiment

The [protocol](../../../QWEN_RECOVERY.md) fixes 32 fitting and 8 check source
documents, each with a 64-token prefix: 2,048 fitting and 512 check tokens.
Qwen Base revision `da87bfb608c14b7cf20ba1ce41287e8de496c0cd` uses saved layer-0
factors from ticket 008. The experiment ran source `16e16dd`, before rebasing
onto merged tickets 008/009. [The raw report](calibrated/report.json) records
the exact module hashes, source manifest, token hashes, factor provenance,
software, numerical modes, frozen-state hashes and memory measurements.

FP32, eager attention, disabled TF32 and deterministic algorithms were used.
The original criterion required final fitting **and** check NMSE at most
`1e-4` for projection outputs or `1e-3` for logits, plus 100-fold reduction
from each partition's initial NMSE. Students ran 400 projection or 200 logit
updates using Adam at constant learning rate `.01`, microbatch 1, accumulation 8.

| Case | Final fitting NMSE | Final check NMSE | Check improvement | Original result |
| --- | ---: | ---: | ---: | --- |
| `independent-layer-0.2` | `2.01799e-09` | `2.0633e-09` | 1.74e+08× | Pass |
| `independent-layer-0.8` | `2.0187e-09` | `2.06398e-09` | 1.74e+08× | Pass |
| `independent-full-0.2` | `0.00658972` | `0.00943011` | 5.12× | **Fail** |
| `independent-full-0.8` | `0.00271421` | `0.00414849` | 4.46× | **Fail** |
| `cutoff-layer-0.3` | `4.58022e-14` | `4.47238e-14` | 1.39e+12× | Pass |
| `cutoff-layer-0.85` | `0` | `0` | exact zero | Pass |
| `cutoff-full-0.3` | `0.000763887` | `0.000821852` | 9.79× | **Fail** |
| `cutoff-full-0.85` | `6.16889e-07` | `6.6132e-07` | 3.95e+03× | Pass |

All eight cases retained identical frozen backbone/factor/bias hashes before
and after fitting. Per-case `metrics.jsonl`, `recovery.json` and `run.json` live
under [calibrated/](calibrated/). Large checkpoints, source text, token arrays
and teacher tensors remain outside Git.

![Original fixed-budget fitting curves and check endpoints](calibrated-loss.png)

## Parameter interpretation

| Full-logit case | Start | Final value at 200 updates | Known value |
| --- | --- | --- | --- |
| `independent-full-0.2` | all 0.20 | mean 0.281808; range 0.110187–0.500792 | all .5 |
| `independent-full-0.8` | all 0.80 | mean 0.684275; range 0.440597–0.905623 | all .5 |
| `cutoff-full-0.3` | 307.50 | 563.771423 | 615 |
| `cutoff-full-0.85` | 871.25 | 614.214050 | 615 |

Projection matching puts independent-gate means near `.5`, but does not
identify every gate: the lower-start run ends with mean `.499511`, range
`.269059–.499998`; the upper-start run has mean `.500489`, range
`.500002–.730941`. Their matrix relative errors are about `.00122` despite
tiny activation error. Behavioral success therefore must not be mislabeled
as complete gate-coordinate recovery.

Follow-up assessment separates behavioral recovery from parameter identification.
Identification tolerances are cutoff within one component of 615, or every
independent gate within `.01` of `.5`. Behavioral bounds remain absolute NMSE
`<=1e-4` for projection outputs and `<=1e-3` for logits on fitting and check
inputs, without an initial-loss ratio or a requirement to identify every gate.
The original flags above remain unchanged. A separate `<=1e-8` NMSE diagnostic
labels output error as numerically near zero; passing a finite behavioral bound
does not establish that stronger agreement.

## Longer training on the original 32 fitting documents

The [continuation report](extended/report.json) preserves exact checkpoint
migrations, per-case curves and frozen-state hashes. Adam state, RNG and data
order were resumed from the step-200 states; only the constant-schedule horizon
was extended. All completed cases retained identical frozen-state hashes.

| Case | Actual total steps | Final parameter values | Absolute parameter error | Parameter result |
| --- | ---: | --- | ---: | --- |
| Cutoff `.3` | 400 | `615.002075`, target `615` | `.002075` components | Pass |
| Independent `.2` | 400 | mean `.325148`; range `.097072–.663913` | max `.402928`; RMSE `.203018` | **Fail** |
| Independent `.8` | 350 | mean `.616957`; range `.342706–.916803` | max `.416803`; RMSE `.162415` | **Fail** |

This continuation's original finite wall-time policy stopped the last case at
350 steps. Its 550 additional updates used 1,384.111050 seconds, for
3,558.148877 cumulative seconds including the original attempts. Its
`budget_limited` status is retained; it is not a completed three-by-400-step run.
Later expanded-data stages have no GPU wall-time cap.

![Actual gate values and known-parameter errors](parameter-recovery.png)

The scalar construction recovers its known cutoff with more steps. Independent
gate means improve, while the worst gate errors remain large. This motivates
testing more fitting inputs rather than declaring all gates recovered.

## Expanded fitting inputs

The [10× manifest](fineweb-10x-manifest.json) contains 320 fitting and the same
eight check documents: 20,480 fitting and 512 check tokens. Source row/content
hashes and all original token prefixes are unchanged. The bounded acquisition
inspected 328 rows and transferred 5,957,620 bytes.

The 10× and 100× stages start from preceding saved gate values, with fresh Adam
state and 400 new updates per unresolved case. Their online frozen-teacher targets
match the original cached-target objective, as checked on small CPU models.
Targets occupy the accumulation window in memory; no full-vocabulary target
files are written. Projection cases that missed full gate identification are
included alongside unresolved full-logit cases.

The [completed 10× report](scaled-10x/report.json) preserves 1,600 added updates
across four cases, taking 1,892.084346 seconds. Its original gate-identification
flags are retained. Output error is assessed separately:

| Case | Original 32-document probe MSE | Check MSE | Check NMSE | Absolute output bound |
| --- | ---: | ---: | ---: | --- |
| Independent full `.2` | `.0951595` | `.1189755` | `.00521017` | **Fail** |
| Independent full `.8` | `.00515331` | `.00839857` | `.000367790` | Pass, not numerical zero |
| Independent layer `.2` | `4.28123e-10` | `4.28058e-10` | `5.33447e-10` | Pass; near-zero layer error |
| Independent layer `.8` | `4.28117e-10` | `4.28048e-10` | `5.33435e-10` | Pass; near-zero layer error |

[Re-evaluation on all 320 fitting documents](scaled-10x/full-fitting-assessment.json)
confirms upper-start full-logit
NMSE `.000407630`, with check NMSE `.000367790`; both satisfy `<=.001`.
The lower-start case has full-fitting NMSE `.00611944` and check NMSE
`.00521017`, exceeding the same bound. Full-logit fitting MSE is `.00908487`
and `.13638434`, respectively. A bounded pass is distinct from numerical
agreement: upper-start full-logit check relative L2 error remains about 1.9%.

The independent layer cases demonstrate why identification is separate:
their gate ranges remain approximately `.340002–.500001` and
`.500000–.659998`, despite near-zero selected-projection error on both the
expanded fitting set and check inputs. These are projection measurements,
not a claim about all full-model logits.

![Distillation loss and gate values after 10× fitting data](expanded-10x-loss-and-gates.png)

The [100× manifest](fineweb-100x-manifest.json) contains 3,200 fitting documents
and 204,766 fitting tokens, with the original eight check documents unchanged.
Its first 328 token rows exactly match the 10× sample. Acquisition inspected
3,208 rows and transferred 11,837,425 bytes.

The [completed 100× report](scaled-100x/report.json) contains 400 further updates
for the lower-start full-logit case, taking 1,323.832833 seconds. Its retained
trajectory now totals 1,200 updates. Fitting MSE on all 3,200 documents is
`.14158713` (NMSE `.00626387`); check MSE is `.09918622`
(NMSE `.00434356`). Both remain above the absolute NMSE bound `.001`.
The fixed original fitting probe remains near MSE `.10`; adding data has not
resolved that plateau. Frozen-state hashes remain identical.

The mean gate moves `.392016 → .422390` and gate RMSE falls
`.160373 → .143807`, while the range widens from `.031094–.823926`
to `.013363–.905789`. Thus the average and aggregate parameter error improve
without every component approaching `.5`.

![Distillation loss and gate values after 100× fitting data](expanded-100x-loss-and-gates.png)

### Learned gates by singular-component rank

The profiles compare final full-logit gates: the lower start after 100× data
(1,200 retained updates), and the upper start after 10× data (750 retained
updates). These are different training budgets, not a controlled initialization
comparison. The known target places all 1,024 gates exactly at `.5`.
Only 65 lower-start gates and 114 upper-start gates are within `.01` of `.5`.
The upper-start mean is `.552384`, with gate RMSE `.101489`.
The x-axis is component rank in the saved descending singular-value order;
the y-axis is effective gate value. Both panels use the same scales, with the
known target marked by a horizontal line.
[Plot data](gate-profiles.json) include all effective gate values and checkpoint
hashes; `plot_curves.py --gate-profile-checkpoint PATH` can be repeated to
regenerate the comparison from saved gate checkpoints.

![Learned independent gates versus component rank](gate-profiles.png)

The same rank-versus-gate comparison for the smooth cutoff uses
`g_i = sigmoid((c-i)/2)`, with known `c=615`. Both full-logit cases used only
the original 32 fitting documents: the lower start reaches `615.002075` after
400 updates; the upper start reaches `614.214050` after 200 updates.
The left panels show all 1,024 components and the right panels magnify ranks
600–630, where the transition occurs. Gate-vector RMSE against the known
target is `1.87215e-5` and `.00708103`, respectively.
[Cutoff plot data](cutoff-profiles.json) record effective gates, known target
curves, temperature, cutoffs and checkpoint hashes.

![Learned smooth cutoff gates versus component rank, with transition detail](cutoff-profiles.png)

### Probability diagnostics

[Read-only output comparisons](output-distributions.json), generated by
`diagnose_outputs.py` at source `be6ff98`, distinguish a per-token common logit
shift from changed vocabulary probabilities. A common shift preserves softmax,
so raw MSE alone cannot identify that distinction. On the unchanged 512 check
tokens, the lower-start 100× checkpoint has raw MSE `.09918622`, of which
`.02836664` is common-shift error and `.07081957` is centered error.
Teacher-to-student KL at temperature 1 averages `.02189259` nats per token;
top-1 vocabulary predictions agree on 470/512 tokens (91.80%).
The plateau therefore includes probability differences, not just a common shift.

The upper-start 10× checkpoint has KL `.00178627` nats/token and 496/512
top-1 agreement (96.875%). The recovered scalar-cutoff control has KL
`6.68440e-11` and 512/512 agreement. Top-1 agreement compares model predictions;
it is not accuracy against text labels. These diagnostics do not change the
training MSE or retrospectively replace its acceptance bounds.

### Delayed optimization in the larger-data trace

The lower-start full-logit run on 32,000 fitting documents shows a delayed
drop in error on the unchanged original fitting probe. MSE remains near `.10`
before falling to `.00981079` at retained update 2,450 (1,250 updates into the
larger stage). Probe NMSE is `.000439547`; mean gate is `.485004` and gate RMSE
is `.104394`. The gate mean moves smoothly through the sharper output-error
transition.

![Partial larger-data trace showing delayed optimization](delayed-optimization.png)

[The partial snapshot](scaled-1000x-partial/report.json) records the original
report/source hashes and explicitly marks final evaluation as incomplete.
[Training and probe measurements](scaled-1000x-partial/independent-full-0.2/metrics.jsonl)
and [run settings](scaled-1000x-partial/independent-full-0.2/run.json) reproduce
this figure. The snapshot omits the large document manifest, retaining its
canonical digest, immutable data source, token hash and partition sizes.
The original report was still marked `started`; this snapshot does not
establish the later run status or a new completed recovery verdict.

This is a delayed fitting-error transition. Check measurements exist only at
completed-stage endpoints, so the figure cannot establish delayed held-out
generalization or identify a mechanism. Larger-data stages also change fitting
data and reset Adam; they do not isolate the cause of the transition. The partial
trace is excluded from the learnability reassessment.

Further escalation is driven by output error, with gate mismatch reported
separately. Longer stages retain at most four intermediate checkpoints plus
the final gates to limit disk use; their actual interval is recorded in the
report and run configuration. Stages also add
updates and reset Adam, so they do not isolate a causal effect of fitting-set
size. The reused check inputs monitor adaptive follow-ups, not a new untouched
test set.

## Reconstruction and numerical floors

Same-basis teacher/student error and reconstruction of the original dense model
are distinct. The calibrated all-open check passed all 40 documents. Fitting-only
dense-SVD/repeat calibration measured a floor of `9.67804e-12` NMSE and fixed
an allowance of `9.67804e-11`, below its `1e-8` hard ceiling. Maximum
factorized/original NMSE was `1.17995e-11`; maximum factorized/dense NMSE was
`4.40543e-12`. Original repeated forwards were identical.

The earlier [strict-preflight failure](attempt2-fidelity-failure.json) and
[loader failure](attempt1-loader-error.json) remain historical evidence.
The former failed an elementwise valid-token logit check on source row 7;
calibration compares dense-SVD, original and factorized arithmetic rather than
discarding that prefix. Weight and strict projection checks remain required.

## Budget, provenance and limits

The calibrated run completed 2,400 updates in 2160.185732 seconds.
Earlier zero-update attempts used 13.852095 seconds, for 2,174.037827 seconds
total before continuation. Original time and update caps remain attached to
that experiment. Later larger-data stages use separate reports and budgets.

Teacher payload was bounded by per-document files: about 1.49 GiB per teacher,
with at most 381 MiB of target tensors during accumulation prefetch. These
bounds exclude model/autograd, serialization and allocator overhead.

These results concern known targets in one matrix and a tiny convenience sample.
They do not measure task performance, full pretraining-data recovery, multiple
intervened layers, or semantic identities of singular components. Longer runs
and expanded fitting data must report actual gate errors, unchanged check
documents and source identities. [Post-rebase CPU checks](rebase-verification.md)
establish integration compatibility, not additional pretrained convergence.
