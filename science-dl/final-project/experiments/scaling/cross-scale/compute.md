# Parameter, exposure and compute disclosures

Exact model counts follow the pinned Qwen3 configuration and match actual counted 1.7B/4B metadata. All methods target the same three MLP projections per layer. LoRA rank one is not parameter matched. Selected examples come from the scalar history at the actual selected step, including exact zero for selected step zero. Final exposure includes later training before stopping.

| Size | Method | Total parameters | Trainable | LR | Selected examples | Final examples | Fit driver seconds | Max recorded training peak GiB |
|---|---|---:|---:|---|---:|---:|---:|---:|
| 0.6B | independent | 596,049,920 | 86,016 | [0.3] | 94,729 | 153,305 | 27762.869 | 8.937 |
| 0.6B | cutoff | 596,049,920 | 84 | [0.3] | 102,706 | 144,660 | 29855.517 | 8.937 |
| 0.6B | lora | 596,049,920 | 344,064 | [0.001] | 150,122 | 198,933 | 33703.748 | 7.776 |
| 1.7B | independent | 1,720,574,976 | 172,032 | [0.3] | 77,876 | 140,794 | 61652.586 | 11.179 |
| 1.7B | cutoff | 1,720,574,976 | 84 | [0.3] | 81,300 | 148,994 | 68201.738 | 11.177 |
| 1.7B | lora | 1,720,574,976 | 688,128 | [0.001] | 148,973 | 208,176 | 84925.878 | 10.065 |
| 4B | independent | 4,022,468,096 | 276,480 | [0.3] | 117,689 | 165,320 | 145208.928 | 18.282 |
| 4B | cutoff | 4,022,468,096 | 108 | [1.0] | 42,830 | 98,330 | 97823.402 | 18.277 |
| 4B | lora | 4,022,468,096 | 1,327,104 | [0.001] | 126,334 | 187,892 | 139741.231 | 15.621 |

| Size | Transfer model-driver seconds | Transfer qualifications seconds | Used-factor bytes | Preparation invocation seconds |
|---|---:|---:|---:|---:|
| 0.6B | 43853.827 | 246.047 | 1409630208 | 79.46740891225636 |
| 1.7B | 51827.377 | 997.226 | 5638852696 | 572.1050801184028 |
| 4B | 90453.307 | 2942.722 | 13592182928 | 2111.633366746828 |

Historical 0.6B LoRA pilots: 32,389.597290931735 driver seconds across 24 task-specific candidates, 1,023 main optimizer updates; not total historical tuning cost. Larger model known pilot and fitting-qualification intervals are consolidated in tuning-costs.md with partial coverage, failures and exclusions; truly missing durations remain null. In particular, zero qualification seconds in a full-fit collector with no qualification references means excluded/uncollected, not zero campaign cost. Original failed/retry/corrective intervals and unknown proof timing remain in cost-scope.json. Do not sum nested cost fields as disjoint components.

Native fitting hardware includes RTX 3090, RTX 4090 and A100 80GB; 4B common-transfer scoring used RTX 3090/4090; exact host/UUID/runtime per fit is in own-task.jsonl. Per-fit software/numerics and 028 basis-specific precision bridge checks are retained in precision-bridge.json. Production uses FP32 factors and FP32/eager execution; larger bases use FP64 SVD cast to FP32 rather than the historical 0.6B FP32 factorization. These accepted roundoff controls are fixture-specific, not cross-scale model-state or CE equivalence. Original failed strict diagnostic flags stay visible and are distinct from scoped numerical acceptance.

Training peaks reset by Trainer construction and final-phase values have a different scope; the maximum reported training peak is not whole-campaign memory. Transfer peaks accumulate within persistent workers and are upper bounds. Factor preparation seconds cover only the recorded used-basis invocation; earlier attempts/download are excluded or unknown. Historical 0.6B preparation records 1,409,630,208 factor bytes and 79.46740891225636 seconds for 82 new FP32 CUDA gesvd decompositions; two inherited factors were reused. Their inherited preparation cost remains null, so 79.467s is not total84-basis lifetime cost. No complete allocated-device GPU hours or FLOPs are inferred. Native driver seconds include loading, validation, assessment, state checks and recovery, not isolated optimizer/kernel time.

## Known pilot and fitting-qualification intervals

[The cost ledger](tuning-costs.md) now consolidates available larger-model native intervals with explicit completed/incomplete splits:1.7B pilots76,245.70658935094s and fitting qualifications19,046.30317532271s;4B pilots47,541.62788208434s and fitting qualifications13,751.639237814117s. These known partial sums are not complete campaign cost. Two incomplete1.7B qualifications contribute635.9250137791969s; raw failures are preserved. Unknown/no-report durations remain null. Transfer qualification and native fitting/corrective costs are separately scoped, and overlapping optimizer windows are not added.

## Bounded source/runtime bridge

[The exact bridge/preparation source](bridge-preparation-source.json) and [compact table](bridge-preparation.csv) retain the accepted record references and caveats. The accepted old-versus-model-configured 0.6B source comparison uses one RTX4090, the same recorded PyTorch2.14.1+cu126/Transformers5.20.2/Python3.13.1 runtime, five fixture rows and 36 total diagnostic optimizer updates across three methods. The archived comparison records 6,698 checks for each gate method and 8,042 for LoRA, with maximum reported absolute error zero. This bounds source parity on those fixtures; it is not a new cross-version, cross-hardware or all-task precision equivalence result, and it authorizes no new evaluations. The three method counts agree with the independent exact configuration formula and recorded1.7B/4B counts. FP64 per-matrix times overlap preparation invocation time and must not be added to it. No inherited/failed-preparation or whole-campaign cost is invented.
