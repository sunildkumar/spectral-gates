# Independent gates initialized at 0.5

**Status: prepared; execution and scientific verification pending.** The earlier
0.99 runs and their [gate analysis](gate-movement/README.md) remain separate.

Does starting independent spectral gates at 0.5 lead to a different learned
distribution than starting at 0.99, at matched first-pass token exposure?
This comparison changes only the initial normalized gates. It starts all
86,016 independent logits at zero, with fresh optimizer and RNG state.

| Setting | Both initialization runs |
| --- | --- |
| Model and factors | Pinned Qwen3-0.6B Base; original unscaled factors for all 84 MLP matrices |
| Training data | Existing 32,768 FineWeb documents; 61,133 chunks; 22,284,357 valid targets |
| Context and batch | 512 maximum; 4 chunks × 16 accumulation; 64 effective chunks |
| Objective | All valid next-token CE; whole-window target normalization; no regularizer |
| Optimizer | Adam, LR 0.03, betas (0.9, 0.999), epsilon 1e-8; no weight decay or clipping |
| Scheduler | Original cosine horizon of 1,000 updates; no warmup |
| Seeds | Initialization 11, training 13, shuffle 17 |
| Exposure endpoint | Step 956; final window 13 chunks / 4,751 valid targets |
| Evaluation | LM every 100 updates; downstream every 250; initial, final, selected reload |
| Selection | Minimum LM CE, earliest exact tie, step zero eligible |
| Stopping | One complete existing data pass; plateau evidence retained diagnostically |

No cutoff fit, data resampling, LR sweep, task-supervised fitting, amplification
or SVD recomputation is part of this comparison. The earlier 0.99 lineage was
interrupted at step 400 and then resumed exactly through step 956; the fresh 0.5
lineage uses the same first-pass endpoint directly. Both use the original
1,000-update cosine horizon.

At initialization, each targeted matrix is intentionally halved. This changes
the model function and may increase initial loss substantially. Source-repeat,
dense-SVD and all-open controls test reconstruction separately; the initialized
model's deviation from the source is the intended intervention. Instability
would be reported before changing any other experimental variable.

Persistent output:
`/millcreek/home/sunil/nyu-artifacts/science-dl/ticket020/independent-init05-first-pass-v1`.
Historical runs are read only. Durable checkpoints include gate logits,
immutable factor references, optimizer, scheduler, RNG, cursor, selection and
diagnostic patience. The executed sources and configuration are preserved.

Reproduce with the existing general runtime, pinned cache and deterministic
environment described in the [runner guide](../../FINEWEB_GATE_TRAINING.md):

```sh
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python train_fineweb_gates.py \
  --formulation independent --physical-gpu 0 \
  --initial-gate 0.5 --first-pass --microbatch-size 4 \
  --max-steps 1000 --learning-rate 0.03 \
  --lm-interval 100 --downstream-interval 250 \
  --output /path/to/new/independent-init05-first-pass-v1
```

Report initial, LM-selected and final states separately, including full
per-task results, matching learning/LM/downstream curves, gate distributions
and near-zero counts. A different mask does not establish semantic knowledge
or causal component importance. This is one paired initialization comparison,
not a multi-seed estimate.
