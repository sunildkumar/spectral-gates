# Independent gate initialization at matched token exposure

Change only the uniform initial gate from 0.99 to 0.5, with the same frozen model/factors, data order, optimizer and cosine schedule. Both runs consume the existing first pass: **956 updates, 61,133 chunks and 22,284,357 valid targets**. LM validation alone selects checkpoints; downstream scores remain diagnostic.

The 0.5 start learns a broad, continuous attenuation pattern. All 86,016 final gates remain strictly between 0.01 and 0.99; only 57 fall below 0.1. It does **not** reproduce the earlier near-zero/binary-mask pattern. At this matched budget, its selected LM loss and downstream macro score are both worse than those of the 0.99 start. This establishes sensitivity to initialization for this paired run; it does not establish convergence or what another budget would produce.

## Held-out behavior

| Initialization | State | Step | LM token CE | Frozen macro score |
| --- | --- | ---: | ---: | ---: |
| Untouched model | Base | — | 3.060711653 | 46.958243290 |
| g=0.99 | initial | 0 | 3.062688977 | 47.455506727 |
| g=0.99 | selected | 956 | 3.052758077 | 47.747731981 |
| g=0.99 | final | 956 | 3.052758077 | 47.747731981 |
| g=0.5 | initial | 0 | 15.860717430 | 24.153985866 |
| g=0.5 | selected | 956 | 3.313455959 | 40.812504431 |
| g=0.5 | final | 956 | 3.313455959 | 40.812504431 |

| LM-selected task score (0–100) | Base | Initial 0.99 | Initial 0.5 | 0.5 − base |
| --- | ---: | ---: | ---: | ---: |
| bios_gender | 76.700 | 76.100 | 52.300 | -24.400 |
| bios_profession | 79.221 | 78.921 | 59.840 | -19.381 |
| counterfact | 18.244 | 17.750 | 14.291 | -3.953 |
| epistemic | 58.300 | 62.500 | 63.000 | +4.700 |
| fever | 54.300 | 55.200 | 52.700 | -1.600 |
| hotpotqa | 11.000 | 12.300 | 12.700 | +1.700 |
| truthfulqa_laser_pointwise | 43.846 | 44.203 | 43.965 | +0.119 |
| truthfulqa_mc1 | 29.376 | 28.274 | 24.725 | -4.651 |
| truthfulqa_mc2 | 45.901 | 44.511 | 39.769 | -6.132 |
| wikidataqa | 32.000 | 34.700 | 31.900 | -0.100 |

The initial 0.5 intervention halves every targeted matrix and substantially changes the model before fitting. Recovery from that initial perturbation is distinct from improvement over the untouched model. Selection includes step zero and keeps the earliest exact CE tie.

![Matched training and LM curves](learning.png)

All curves retain the original update axis. The complete-range panels include the high initial loss; lower panels explicitly show steps 100 onward.

![All downstream trajectories](downstream.png)

Rings show the final LM-selected reloads. The historical parent-selected step 400 event remains in the numeric trajectory but does not replace the continued run’s selection. All ten task scores and regressions are retained; the frozen macro uses the original suite weights.

## Learned coefficient shapes

Counts refer to all **86,016 unweighted normalized coefficients** in the same original SVD coordinates. Below-threshold counts are strict; near-one counts use the stated inclusive threshold. No binarization, ablation, singular-value weighting or new model evaluation is performed.

| Final gate statistic | Initial 0.99 | Initial 0.5 |
| --- | ---: | ---: |
| Minimum | 0.226982981 | 0.027238844 |
| 1% quantile | 0.898074985 | 0.341033067 |
| Median | 0.992161214 | 0.774725407 |
| 99% quantile | 0.998504502 | 0.951796019 |
| Maximum | 0.999510169 | 0.984938025 |
| Mean | 0.986283815 | 0.748806645 |
| g < 0.01 | 0 | 0 |
| g < 0.1 | 0 | 57 |
| g < 0.5 | 10 | 4,353 |
| g < 0.9 | 895 | 77,449 |
| g ≥ 0.99 | 52,669 | 0 |
| g ≥ 0.999 | 170 | 0 |
| g ≥ 0.9999 | 0 | 0 |

![Final and selected gate distributions and full-range maps](gates.png)

The same [0,1] scale and original layer/projection/component order are used for both maps. Selected and final are both step 956 for each run, so their histograms coincide. Counts and quantiles describe attenuation coefficients, not semantic knowledge or the causal importance of components. Full initial/selected/final quantiles and directions relative to each run’s own initialization are in `summary.json`; all 84 matrix summaries are in `per-matrix.jsonl`.

## Verification, cost and limits

Raw example arithmetic, LM selection and diagnostic patience, exact seeded target windows and final cursor, frozen tensors, original factor/source hashes, all 84 final Adam clocks, every cosine learning rate and selected reload identities are audited. The actual 0.5 initialization checkpoint contains exactly zero logits and g=0.5. Focused CPU checks cover resume and partial-window normalization; historical numerical flags and their accepted controls remain preserved. This reporting pass uses CPU only.

The 0.5 process takes **189.46 minutes** including setup and evaluation. The original 0.99 lineage takes **232.15 minutes**, including its extra step 400 final/selected evaluation and restart; evaluation overhead is therefore not identical even though token exposure is. GPU 0 release is checked separately at closure. Online scalar/config tracking is run `5xebyira`, with local offline backup `gs457821` retained. No raw text, prompts or weights are exported.

This is one paired lineage at a finite exposure budget. Differences may reflect the initial function and optimization path, not a uniquely identified gate optimum. Repeated validation and downstream monitoring, per-task regressions and historical benchmark access limit generalization. No multi-seed, causal, semantic, sparsity-optimality or convergence claim follows from these masks.

[`summary.json`](summary.json) retains exact floating-point metrics and quantiles; [`artifacts.json`](artifacts.json) binds executed sources, checkpoints, raw audits, vectors, logs and figures by full SHA256. Numeric training arrays and scalar/task trajectories are kept in readable compact JSON/JSONL. The earlier 0.99 artifacts are unchanged.
