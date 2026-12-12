# Zero-shot evaluation of the joint independent gates

Do independent gates jointly trained on eight tasks improve performance on benchmarks outside those eight tasks? We use the previously selected Ticket 036 gates at Qwen3-0.6B and 1.7B. At each size, we compare the joint gate with the dense checkpoint and the eight independently task-trained gates. All checkpoints were selected before this evaluation. The normalized T/F-selected TruthfulQA specialists match the Ticket 036 and FineWeb comparison. This evaluation does not establish whether the benchmark examples appeared in Qwen pretraining.

## Evaluation protocol

| Benchmark | Official split | Questions | Harness metric | Dataset revision |
|---|---|---:|---|---|
| ARC-Easy | Test | 2,376 | Length-normalized accuracy | `allenai/ai2_arc@210d026faf9955653af8916fad021475a3f00453` |
| HellaSwag | Validation | 10,042 | Length-normalized accuracy | `Rowan/hellaswag@218ec52e09a7e7462a5400043bb9a69a41d06b76` |
| WinoGrande XL | Validation | 1,267 | Accuracy | `allenai/winogrande@01e74176c63542e6b0bcb004dcdea22d94fb67b5` |

The [LM Evaluation Harness v0.4.12](https://github.com/EleutherAI/lm-evaluation-harness/tree/6d642546f4688648fced259eb3302efd36ece5af) builds zero-shot likelihood requests using the task's published prompt and scoring. Each arm uses the same tokenizer, complete labeled split, FP32 weights, and eager attention. The adapter retains the original Qwen3 parameterization. Before and after scoring, the gate tensors are checked against each selected checkpoint. Each worker verifies that removing the gate restores the exact dense parameters.

The paired analysis checks example IDs, document hashes, prompt hashes, and target hashes across all arms. We report per-benchmark joint-minus-dense and joint-minus-specialist-mean differences in percentage points, along with the observed minimum and maximum specialist scores.

## Reproduction

The archived model specifications, selected checkpoints, and original reports are referenced by SHA-256 in `evaluate.py`. On BS1, stage the evaluator and launcher in a read-only directory, and use the archived locked runtime with the separate pinned Harness overlay. The local benchmark Parquet shard paths and their digests are frozen in `evaluate.py`. Run each shard once using a released BS1 device lease:

```bash
bash /path/to/frozen/run-worker.sh SHARD PHYSICAL_GPU /path/to/run/shardSHARD
uv run --no-project --python 3.13 python summarize.py /path/to/run
```

Shards 0 and 1 cover 0.6B, and shards 2 and 3 cover 1.7B. The launcher checks that it is on BS1 and that the requested physical GPU is one of 0–3 before acquiring the existing worker lock. The evaluator checks the device UUID, GPU process table, and previous lease before CUDA use. Use a fresh output directory for each run.

The CPU preflight read all 18 checkpoint digests and all three complete benchmark splits. A six-example CPU integration with the actual 0.6B dense and joint models verified the scoring, the selected gate reloads, and bitwise dense restoration. The full run uses immutable snapshot `a035451e87b5` and writes to the shared archive at `ticket036/unseen-eval-v1/run-01`. The two workers were admitted sequentially by size on BS1 GPUs 0 and 1.

## Results

| Qwen3 size | Benchmark | Dense (%) | Joint (%) | Joint − dense (pp) | Specialist mean (%) | Specialist range (%) | Joint − specialist mean (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| 0.6B | ARC-Easy | 57.95 | 62.29 | +4.34 | 60.19 | 52.02–69.19 | +2.10 |
| 0.6B | HellaSwag | 53.75 | 43.28 | −10.48 | 46.28 | 38.43–52.25 | −3.00 |
| 0.6B | WinoGrande | 58.72 | 54.62 | −4.10 | 56.90 | 54.54–59.27 | −2.28 |
| 1.7B | ARC-Easy | 68.48 | 72.10 | +3.62 | 71.85 | 62.42–79.04 | +0.25 |
| 1.7B | HellaSwag | 66.53 | 53.43 | −13.10 | 58.27 | 48.85–66.12 | −4.84 |
| 1.7B | WinoGrande | 64.40 | 58.33 | −6.08 | 61.89 | 58.09–65.04 | −3.56 |

At both sizes, the joint gate improved ARC-Easy relative to the dense base and the mean of the eight specialists. The joint gate scored lower on HellaSwag and WinoGrande relative to both comparisons. Averaged equally across the three benchmarks, its change from dense was −3.42 points at 0.6B and −5.19 points at 1.7B. The ARC-Easy gain was consistent across the two sizes. The three-benchmark panel showed no general gain.

The [paired audit](results.json) covers all 20 arms and 273,700 scored examples across size, arm, and benchmark. It includes all eight specialist scores per size and benchmark, counts of dense/joint disagreements in each direction, and the four shard report digests. Every shard verified bitwise dense restoration, with identical restoration digests across the two shards of each size. The summed wall time inside the four GPU scoring loops was 257.62 minutes, or 4.29 GPU-hours. Model and factor loading took additional time.

## 4B extension plan

The 4B evaluation retains the same three datasets, benchmark revisions, prompt construction, metrics, FP32/eager evaluation, and eight-specialist baseline. The 4B FEVER arm uses its independently accepted linked-first-fit checkpoint and retains the original failure and finalization provenance. The TruthfulQA arm uses the normalized T/F-selected checkpoint. The archived 4B plan, specialist transfer cohort, and normalized T/F registry are pinned in the evaluator.

After independent acceptance of the distributed 4B joint fit, pin its final `fit/report.json` SHA-256 as the fourth launcher argument. The evaluator verifies that report, the original plan and selection, and the selected gate file digest. The four Floodcity A100 workers use shards 4 to 7. Shard 4 scores both dense and joint on the same device. Shards 5 to 7 score the specialists. With fewer devices, run the remaining unique shards serially as leases release. A shard can run on any separately admitted Floodcity A100. Use the existing worker lock and host/UUID lease checks for each launch.

```bash
bash /path/to/frozen/run-worker.sh SHARD PHYSICAL_GPU /path/to/run/shardSHARD ACCEPTED_REPORT_SHA256
uv run --no-project --python 3.13 python summarize.py /path/to/run --size 4B
```

The eight specialist checkpoint digests, selection records, and 108 matched factor references per checkpoint passed CPU preflight. Scores remain pending the accepted joint checkpoint and GPU admission.
