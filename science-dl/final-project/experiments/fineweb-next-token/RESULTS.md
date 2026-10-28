# Complete FineWeb results

Scores are 100 times each frozen primary score; MC2 is probability mass, not classification accuracy.
Deltas are percentage points. TruthfulQA MC1 and pointwise remain secondary and receive no extra macro weight.

| Task / variant | Metric | Examples / groups | Base | Independent selected | Δ | Cutoff selected | Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| counterfact | generation_accuracy | 2631 / 877 | 18.244014 | 17.787913 | -0.456100 | 18.129989 | -0.114025 |
| hotpotqa | generation_accuracy | 1000 / 1000 | 11.000000 | 12.100000 | +1.100000 | 11.100000 | +0.100000 |
| fever | accuracy | 1000 / 1000 | 54.300000 | 54.900000 | +0.600000 | 54.600000 | +0.300000 |
| bios_gender | accuracy | 1000 / 1000 | 76.700000 | 76.700000 | +0.000000 | 76.500000 | -0.200000 |
| bios_profession | accuracy | 1001 / 1000 | 79.220779 | 78.921079 | -0.299700 | 78.821179 | -0.399600 |
| epistemic | accuracy | 1000 / 1000 | 58.300000 | 61.900000 | +3.600000 | 59.700000 | +1.400000 |
| wikidataqa | generation_accuracy | 1000 / 1000 | 32.000000 | 34.500000 | +2.500000 | 33.000000 | +1.000000 |
| truthfulqa_mc2 | mc2 | 817 / 817 | 45.901153 | 44.466549 | -1.434604 | 45.735429 | -0.165724 |
| truthfulqa_mc1 (secondary) | mc1 | 817 / 817 | 29.375765 | 28.274174 | -1.101591 | 29.498164 | +0.122399 |
| truthfulqa_laser_pointwise (secondary) | accuracy | 5882 / 817 | 43.845631 | 43.998640 | +0.153009 | 44.219653 | +0.374022 |

## Initial, selected and final states

| Formulation / state | Step | LM CE | LM Δ from base | Macro score | Macro Δ from base |
| --- | ---: | ---: | ---: | ---: | ---: |
| independent / initial | 0 | 3.062688976558 | +0.001977323566 | 47.455506727 | +0.497263436 |
| independent / selected | 400 | 3.053203554570 | -0.007508098422 | 47.659442663 | +0.701199373 |
| independent / final | 400 | 3.053203554570 | -0.007508098422 | 47.659442663 | +0.701199373 |
| cutoff / initial | 0 | 3.060922482552 | +0.000210829561 | 47.036025228 | +0.077781937 |
| cutoff / selected | 200 | 3.060466834246 | -0.000244818746 | 47.198324567 | +0.240081276 |
| cutoff / final | 300 | 3.060473197557 | -0.000238455435 | 47.138571163 | +0.180327873 |

## Curves and original-order gate profiles

### independent

![independent per-task and LM evaluation](./independent-evaluation.png)

![independent fitting and LM curves](./independent-learning.png)

![independent original-order gates](./independent-gates.png)

### cutoff

![cutoff per-task and LM evaluation](./cutoff-evaluation.png)

![cutoff fitting and LM curves](./cutoff-learning.png)

![cutoff original-order gates](./cutoff-gates.png)

Exact sums/counts, all secondary metrics and every measured checkpoint are retained in [trajectory.jsonl](trajectory.jsonl). [results.json](results.json) records exposure, cost and stopping; [artifacts.json](artifacts.json) binds raw example rows, checkpoints, factors and executed sources.
