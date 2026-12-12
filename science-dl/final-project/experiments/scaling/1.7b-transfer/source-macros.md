# Per-source eight-task macros

Each source macro averages the eight complete primary destination columns. Entries below show **raw score / Δ base / Δ initialization**. LoRA initialization contrasts are **N/A (unmeasured)**; dense base is not substituted.

| Source | Independent | Cutoff | Rank-1 LoRA |
|---|---:|---:|---:|
| counterfact | 0.53290 / -0.00618 / -0.00810 | 0.49817 / -0.04091 / -0.04071 | 0.53336 / -0.00572 / N/A (unmeasured) |
| hotpotqa | 0.55220 / +0.01311 / +0.01119 | 0.54246 / +0.00337 / +0.00358 | 0.57930 / +0.04021 / N/A (unmeasured) |
| fever | 0.55027 / +0.01119 / +0.00926 | 0.49705 / -0.04203 / -0.04182 | 0.57200 / +0.03292 / N/A (unmeasured) |
| bios_gender | 0.53228 / -0.00680 / -0.00872 | 0.49197 / -0.04712 / -0.04691 | 0.56045 / +0.02137 / N/A (unmeasured) |
| bios_profession | 0.48629 / -0.05280 / -0.05472 | 0.51790 / -0.02118 / -0.02098 | 0.53141 / -0.00767 / N/A (unmeasured) |
| epistemic | 0.59032 / +0.05124 / +0.04932 | 0.53218 / -0.00690 / -0.00670 | 0.59209 / +0.05301 / N/A (unmeasured) |
| wikidataqa | 0.58630 / +0.04722 / +0.04529 | 0.54820 / +0.00912 / +0.00933 | 0.60097 / +0.06189 / N/A (unmeasured) |
| truthfulqa | 0.54101 / +0.00192 / +0.00000 | 0.53888 / -0.00021 / +0.00000 | 0.53908 / +0.00000 / N/A (unmeasured) |
