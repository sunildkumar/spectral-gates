# Independent gates initialized at 0.5

**Status: complete and verified; unmerged, awaiting review.** The 0.5 start
selects step 956: LM CE **3.313455959**, frozen macro **40.812504431**.
At the same exposure, the 0.99 start achieves **3.052758077 / 47.747731981**.
The new gates remain continuous: mean **0.748807**, median **0.774725**,
no values below 0.01 and only 57 below 0.1. GPU 0 is released and monitoring is
stopped. See the [paired results and plots](initialization-comparison/README.md).
The earlier 0.99 runs and their [gate analysis](gate-movement/README.md) remain separate.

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

The executed training source is commit
`cd4dbfa637bf5cbcbf9bf46abd938930385785f7`; launch PID 2918199 owned Python
PID 2918203, which has exited. The saved initial checkpoint contains exactly 86,016 zero logits
and normalized gates exactly 0.5. Configuration, prepared-data identity,
original-factor references and frozen tensors match the original 0.99 run.
The eight focused runner/continuation CPU checks pass, including exact resumed
versus uninterrupted updates and partial-window normalization.

Online W&B run `5xebyira` is available in the established CoreWeave
`sunildkumar-nyu/qwen-spectral-gates` project. A CPU relay replays and follows
the authoritative scalar journal without restarting or modifying training.
Its configuration and initial LM CE **15.860717430067943** were independently
read back from the remote API and match local records exactly. Local offline
backup `gs457821` remains separate. The initially high CE is measured, not a
reason to stop or change settings.

The finished online run also reproduces all 956 training loss points and the
final/selected LM and macro metrics exactly. All162 raw evaluation artifacts,
all 956 target windows, the final 13-chunk / 4,751-target denominator, Adam clocks,
cosine learning rates, frozen tensors and selected reload identities pass their
audits. The original 0.99 evidence is unchanged. The process takes 189.46 minutes
(3.1577 allocated GPU-hours), including setup and evaluation.

Launch and startup checks live beside the run in
`independent-init05-first-pass-launch-v1.json` and
`independent-init05-first-pass-start-verified-v1.json`. Inside the run,
`online-tracking-source.py`, `online-tracking.json` and
`online-tracking-verified-v1.json` preserve the relay implementation, source
hash, live delivery state and remote verification. The training report
truthfully retains its original offline mode; these separate records describe
the subsequently enabled online delivery.
The final API check is in `online-tracking-final-verified-v1.json`; GPU release
and disabled recurrence are recorded beside the run in
`independent-init05-first-pass-closure-v1.json`. The reporting source is commit
`6086e783bd1fd6635835c83e8bbed28662f64b7f`; the report binds its executed copy.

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

After completion, `report_fineweb_initialization.py --root <ticket020-directory>
--output <new-comparison-directory>` audits the fresh run and compares it with
the immutable, previously audited 0.99 first pass. It exports paired learning
and downstream curves, final/selected coefficient distributions and maps,
per-matrix statistics and exact artifact references. Its diagnostic-patience
audit explicitly distinguishes first-pass completion from the historical
plateau stop. Historical parent-selected reloads remain in the trajectory but
cannot substitute for the continued run's final LM selection.
