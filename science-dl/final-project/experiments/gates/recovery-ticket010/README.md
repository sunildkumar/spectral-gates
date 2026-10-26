# Known-parameter recovery in frozen Qwen

**DO NOT MERGE: required recovery remains incomplete.** The original eight-run
experiment completed, but three of four full-logit cases missed its declared
behavioral criteria. Follow-up stages separate output recovery from gate
identification; passing CPU integration checks does not establish recovery.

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

Expanded stages start from preceding saved gate values, with fresh Adam state
and 400 new updates per unresolved case. Their online frozen-teacher targets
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

The lower-start full-logit case continues on that data. Further escalation is
driven by output error, with gate mismatch reported separately. Stages also add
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
