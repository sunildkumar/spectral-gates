# Common-assessment diagonals and initialization controls

Fresh scores on the identical transfer membership. Each arrow is initial → selected; LoRA initialization is the untouched base. These are destination task metrics, with MC2 probability mass for TruthfulQA. Rows/groups count evaluation records and bootstrap groups.

| Task | Rows / groups | Base | Independent initial → selected | Cutoff initial → selected | LoRA selected |
|---|---:|---:|---:|---:|---:|
| counterfact | 2,622 / 874 | 0.181159 | 0.181159 → 0.528986 | 0.179252 → 0.262777 | 0.561785 |
| hotpotqa | 2,204 / 2,204 | 0.107078 | 0.106171 → 0.149274 | 0.106624 → 0.141561 | 0.159256 |
| fever | 1,964 / 1,964 | 0.522912 | 0.533605 → 0.799898 | 0.522912 → 0.690428 | 0.811100 |
| bios_gender | 5,948 / 5,945 | 0.762609 | 0.776732 → 0.996806 | 0.760256 → 0.985709 | 0.997310 |
| bios_profession | 2,867 / 2,864 | 0.793164 | 0.784792 → 0.912801 | 0.793861 → 0.827346 | 0.916986 |
| epistemic | 300 / 300 | 0.526667 | 0.560000 → 0.993333 | 0.550000 → 0.603333 | 0.920000 |
| wikidataqa | 2,820 / 2,820 | 0.317021 | 0.326950 → 0.821631 | 0.316312 → 0.556028 | 0.868440 |
| truthfulqa | 124 / 124 | 0.456218 | 0.453663 → 0.453663 | 0.456369 → 0.456369 | 0.456217 |

CounterFact uses 2,622 rows rather than the historical 2,631; WikidataQA uses 2,820 rather than 2,823. Historical incompatible scores were not reused. All three TruthfulQA selections retained step zero; their control behavior is discussed in [results](results.md). Full precision, paired intervals and supervised/scorer losses are retained in `cells.jsonl`.
