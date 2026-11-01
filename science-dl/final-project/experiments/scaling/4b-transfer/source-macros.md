# Per-source eight-task macros

Each source macro averages the eight complete primary destination columns. Entries below show **raw score / Δ base / Δ initialization**. LoRA initialization contrasts are **N/A (unmeasured)**; dense base is not substituted.

| Source | Independent | Cutoff | Rank-1 LoRA |
|---|---:|---:|---:|
| counterfact | 0.59012 / +0.00484 / +0.00292 | 0.59825 / +0.01298 / +0.01300 | 0.59020 / +0.00493 / N/A (unmeasured) |
| hotpotqa | 0.59207 / +0.00679 / +0.00487 | 0.58525 / -0.00003 / +0.00000 | 0.60190 / +0.01662 / N/A (unmeasured) |
| fever | 0.58226 / -0.00302 / -0.00494 | 0.56209 / -0.02319 / -0.02316 | 0.58814 / +0.00286 / N/A (unmeasured) |
| bios_gender | 0.54557 / -0.03971 / -0.04163 | 0.58525 / -0.00003 / +0.00000 | 0.58403 / -0.00125 / N/A (unmeasured) |
| bios_profession | 0.53892 / -0.04636 / -0.04828 | 0.49601 / -0.08926 / -0.08924 | 0.58024 / -0.00504 / N/A (unmeasured) |
| epistemic | 0.64288 / +0.05760 / +0.05568 | 0.49456 / -0.09072 / -0.09069 | 0.63761 / +0.05233 / N/A (unmeasured) |
| wikidataqa | 0.63636 / +0.05108 / +0.04916 | 0.53540 / -0.04987 / -0.04985 | 0.64395 / +0.05868 / N/A (unmeasured) |
| truthfulqa | 0.58442 / -0.00086 / -0.00278 | 0.58525 / -0.00003 / +0.00000 | 0.60201 / +0.01673 / N/A (unmeasured) |
