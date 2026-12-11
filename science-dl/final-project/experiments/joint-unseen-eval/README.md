# Zero-shot evaluation of the joint independent gates

Do independent gates jointly trained on eight tasks improve performance on benchmarks outside those eight tasks? We use the previously selected Ticket 036 gates at Qwen3-0.6B and 1.7B. At each size, we compare the joint gate with the dense checkpoint and the eight independently task-trained gates. All checkpoints were selected before this evaluation. The normalized T/F-selected TruthfulQA specialists match the Task 036 and FineWeb comparison. This evaluation does not establish whether the benchmark examples appeared in Qwen pretraining.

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
python summarize.py /path/to/run
```

Shards 0 and 1 cover 0.6B, and shards 2 and 3 cover 1.7B. The launcher checks that it is on BS1 and that the requested physical GPU is one of 0–3 before acquiring the existing worker lock. The evaluator checks the device UUID, GPU process table, and previous lease before CUDA use. Use a fresh output directory for each run.

The CPU preflight read all 18 checkpoint digests and all three complete benchmark splits. A six-example CPU integration with the actual 0.6B dense and joint models verified the scoring, the selected gate reloads, and bitwise dense restoration. The full benchmark results are pending GPU evaluation.
