# Actual bounded diagnostic results

## 0.6B old/new regression

**Accepted for the exact bounded regression at sealed source `b854bd5` against
`305b231`.** All three completed families passed independent raw-archive review.
This closes that regression gate; it does not qualify later source changes or
larger-model training.

| Family | Actual trainables | Full / resumed gradient observations | Old/new maximum reported absolute discrepancy |
| --- | ---: | ---: | ---: |
| Independent gates | 86,016 | 3 / 2 | 0 |
| Cutoff gates | 84 | 3 / 2 | 0 |
| Rank-one PEFT LoRA | 344,064 | 3 / 2 | 0 |

For every old/new archive, independently reconstructed committed exposure from
the literal batch lengths and consumed IDs: **8 examples, 100 input tokens and
14 answer tokens**. Prompt/padding labels are masked and answer labels retained.
Every complete gradient vector is finite; every method actually updates its
parameters. Frozen checks pass for fitting, resumed execution and restored source.

Selected reload CE matches its recorded event. Selected step is 2, validation
steps are `[0, 2, 3]`, and the meaningful-score anchor is five committed examples
in both uninterrupted and resumed runs. Optimizer, scheduler, RNG, data cursor,
exposure, selected state, patience and validation history replay **exactly**.
The resumed gradient suffix is exact too.

The independent review additionally compared old/new batch and discrete state,
initial parameters, sampled valid-position logits, full answer loss vectors,
gradients, final parameters, optimizer/scheduler and RNG directly from the tensor
archives. Their byte hashes match the declared comparator inputs.
No finding rests solely on the launcher's `passed` summary.

These are five diagnostic text rows and a synthetic primary-score schedule,
not actual eight-task validation performance or evidence of full-training
equivalence. The new side exercises the configured model-spec path; no assessment
or research fits were run. Root owns the actual 36-update execution.

Raw outputs:
`/millcreek/home/sunil/nyu-artifacts/science-dl/scaling/regression/actual-r1/`.
Independent per-family checks and archive hashes:
[actual-regression-review.json](actual-regression-review.json).

## 1.7B all-open numerical floor

**Accepted with stated limitations for the numerical floor only.**
The four fixed cases and 84 targets meet the predetermined floor checks.
`accepted_roundoff` remains **false** pending prediction/init controls and
independent scientific acceptance. No larger-model fitting queue may expand
on this result alone.

Independently recomputed comparisons from raw fidelity cases, checked every
valid-token metric and answer loss for finiteness, verified exact fixture IDs and
target counts, and checked the raw evidence hash against the saved summary.

| Comparison | Maximum valid-logit absolute error | Maximum valid-layer relative error | Strict valid-token failures |
| --- | ---: | ---: | ---: |
| Source repeat | 0 | 0 | 0 |
| Dense SVD / source | 0.00232315 | 2.18911e-5 | 144 |
| Factorized / source | 0.00216007 | 2.13975e-5 | 143 |
| Factorized / dense SVD | 0.000535011 | 5.51746e-6 | 38 |

Maximum weight reconstruction relative error is **2.92906e-6**. Maximum answer
CE difference is **3.21865e-5**, below the declared `1e-4` floor limit. Installed
frozen state and original source hashes are unchanged. The larger absolute
layer discrepancy (up to 0.108398) is distinct from the logit errors above;
its relative size and prediction consequences must not be conflated.

All original strict failure flags remain retained: `strict_passed=false`.
The source-repeat and dense/factorized controls support a measured FP32
reconstruction floor, but do not establish harmlessness for all eight task
predictions or for learned scientific deltas. Next action is the frozen
zero-update all-task prediction/init-control plan, followed separately by
training/reload/resume and long-shape qualification.

Execution was FP32/eager with TF32 disabled on B2 UUID
`GPU-78f61f97-3526-216d-f682-95adf299afe8`. Peak allocated/reserved memory was
**17,597,700,608 / 17,955,815,424 bytes**, with 163.62 seconds total elapsed.
These short, maximum-29-token inference cases do not qualify long-context
training memory or campaign throughput.

Raw output:
`/millcreek/home/sunil/nyu-artifacts/science-dl/scaling/preparation/1.7B/numerical-4090-v1/`.
Independent arithmetic, hardware and evidence identities:
[actual-numerical-floor-review.json](actual-numerical-floor-review.json).

All 48 new full-fit reviews remain pending. Both actual diagnostics were launched
by root; the auditor performed CPU-only evidence inspection.
