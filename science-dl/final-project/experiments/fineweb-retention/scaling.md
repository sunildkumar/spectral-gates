# FineWeb retention across Qwen3 Base sizes

Does the FineWeb loss increase found at 0.6B persist at 1.7B and 4B?
For each larger model, score its dense base, the eight selected independent
gates, and the eight selected all-MLP rank-one LoRA adapters. The wider
comparison uses the same 2,048 held-out FineWeb documents, 3,904 ordered
chunks and 1,430,285 valid next-token targets as the
[0.6B evaluation](results.md). All four vocabulary and tokenizer files
have the same SHA-256 digests at the three revisions. The scorer also
checks the resolved end-of-text token ID against the prepared corpus.

The inputs are the selected checkpoints that completed the published
transfer runs, plus the audited native TruthfulQA T/F checkpoint for each
size and method. The two 4B FEVER selections carry their linked
first-fit acceptance and original reports. The fitting runs and checkpoint
selection are fixed before this evaluation.

| Model | Independent gate parameters | Rank-one LoRA parameters |
| --- | ---: | ---: |
| Qwen3-0.6B Base | 86,016 | 344,064 |
| Qwen3-1.7B Base | 172,032 | 688,128 |
| Qwen3-4B Base | 276,480 | 1,327,104 |

## Results at 1.7B

Both methods raised FineWeb loss for all eight source tasks. Independent gates
raised it more than rank-one LoRA on every task. All paired gate-minus-LoRA
95% intervals were above zero. The dense baseline was **2.7961 nats/token**.
The 17 full passes spent **2.20 GPU-hours** scoring, apart from setup and
checkpoint checks.

| Training task | Gate Δ from base | LoRA Δ from base | Gate minus LoRA (95% paired interval) |
| --- | ---: | ---: | ---: |
| CounterFact | +1.9977 | +1.3837 | +0.6140 [+0.5951, +0.6327] |
| HotpotQA | +0.1251 | +0.0522 | +0.0729 [+0.0707, +0.0752] |
| FEVER | +0.1316 | +0.0065 | +0.1251 [+0.1223, +0.1280] |
| Bios Gender | +0.2363 | +0.0169 | +0.2193 [+0.2148, +0.2240] |
| Bios Profession | +0.7090 | +0.0445 | +0.6645 [+0.6531, +0.6754] |
| Epistemic Reasoning | +0.0472 | +0.0012 | +0.0460 [+0.0451, +0.0469] |
| WikidataQA | +0.7143 | +0.3161 | +0.3983 [+0.3907, +0.4061] |
| TruthfulQA T/F | +0.3527 | +0.0052 | +0.3475 [+0.3411, +0.3546] |

Loss changes are in nats per token. The [full summary](scaling-1.7B.json)
preserves the selected checkpoints, all intervals, and original artifact
digests. The [independent audit](scaling-1.7B-verification.json) recomputed
all 17 results from archived chunk losses and recovered every paired point
estimate exactly. The 4B full comparison is in progress.

## Scoring and comparison

The worker uses FP32 eager inference with TF32 disabled. Each checkpoint
must reload exactly, repeat the native cross-entropy comparison on a
shared prefix, preserve active model state, and restore the dense state
and prefix. Production scorers must agree exactly on the dense prefix
and use the same model, target masks, batch size and hardware model
within a size. The base is fully scored once per size. The main
measurements are changes in token-weighted loss from that base and
the paired gate-minus-LoRA difference. Intervals resample whole documents
10,000 times with the same document draws in both arms. They describe
document variation for these fitted checkpoints.

## Reproduction

Use [the model-aware scoring driver](../../evaluate_fineweb_scaling.py)
with the immutable TruthfulQA source and the audited PEFT runtime named in
[the launcher](launch-scaling.sh). Place the driver and
[FineWeb aggregation helpers](../../evaluate_fineweb_retention.py) in the
same immutable scorer directory. From the TruthfulQA source directory,
set `PYTHONPATH` to that source and `UV_PROJECT_ENVIRONMENT` to the
shared runtime, then run the CPU plan preparation for each size.

```sh
CUDA_VISIBLE_DEVICES='' uv run --no-sync --locked --with pyarrow==19.0.1 \
  python "$SCORER/evaluate_fineweb_scaling.py" prepare 1.7B "$RUN/1.7B.json"
```

Repeat with size `4B`. Pass the prepared plan, a new output directory,
host, device index and UUID to the launcher. Run `fever-independent` and
`fever-lora` with `--qualify` first to check both checkpoint families on
the scoring hardware. For full scoring use disjoint worker arms
(`base` plus each task followed by `-independent` or `-lora`).
When all production arms are complete, pass the plan, a new summary
path, and all its worker directories to the driver’s `summarize` command
using the same CPU invocation. The
[paired-dot renderer](plot_scaling.py) takes the 0.6B, 1.7B and 4B
comparison JSON files in that order and a figure output path.
