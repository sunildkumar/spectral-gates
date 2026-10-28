# Generic-text gate fitting

`train_fineweb_gates.py` fits fresh independent gates or smooth cutoffs using
ordinary next-token cross-entropy on ticket017's prepared FineWeb training
partition. It reuses `GateTrainer`, its deterministic sampler, update-window
normalization, diagnostics, optimizer and resume machinery. No CounterFact
examples, downstream labels, teacher outputs or regularization enter training.

This work stacks on reviewed ticket019 commit
`fad2645c3ae81bb2a4ee6eb6af64707c3e14872e`. Its PR base is
`codex/ticket-019-multidataset-evaluation-callback`; the earlier tickets remain
unmerged. The unchanged [baseline artifact index](experiments/base-evaluation/artifacts.json)
supplies the exact suite and baseline identities.

## Data and objective

`load_prepared` verifies original source identities, document separation,
token-array hashes, chunk spans and exact target coverage before fitting.
`PreparedTrainingDataset` retains mmap token/chunk arrays and identifies their
contents through the verified manifest hash and ordered chunk IDs. It avoids
materializing the corpus into the Trainer's generic content-digest path.

`TrainingNextTokenCollator` adds example IDs to the existing `NextTokenCollator`
output. It preserves positional padding, document isolation, one-token overlap,
final short chunks and scored real EOS. The evaluation collator and scorers are
unchanged. `NextTokenCrossEntropy` shifts logits/labels once, sums valid-token
NLL, and checks the declared denominator. The shared Trainer divides each
microbatch sum by the **whole accumulation window's** valid-target count,
including partial windows at epoch boundaries.

The prepared training sample contains 32,768 documents, 61,133 chunks and
22,284,357 targets; LM validation contains 2,048 different documents, 3,904 chunks
and 1,430,285 targets. Context is at most 512 tokens. An effective batch of
64 chunks has a varying number of targets; it does not imply 64 × 511 targets.
The runner computes exact exposure from the seeded chunk permutations and
checks it against the Trainer's observed cumulative count.

## Selection, stopping and diagnostics

`LMSelectionMonitor` extends the existing `ValidationMonitor` and reuses its
`SuiteEvaluator` and append-only journal. Default LM and downstream intervals
are 100 and 250 updates in the approved research plan, with initial/final measurements and a separate
selected-reload phase. The complete downstream suite remains diagnostic.

Minimum LM validation CE selects the checkpoint; step zero is eligible and an
exact tie keeps the earliest step. Patience has a separate CE anchor. A
measurement resets the anchor and miss count only if its CE improves at least
0.1% relative to that anchor. Smaller improvements can still replace the
selected checkpoint without resetting patience. Three consecutive misses stop
training once at least 300 updates have completed. The true best, anchor, miss
count and last processed measurement step survive checkpoint resume. Reusing an
event at the same step cannot advance patience.

Every update records valid-target counts, loss, actual learning rate, total and
per-target gradient/update norms, gate ranges/mass, cutoffs and CUDA memory.
Initial/final/selected profiles preserve every component in original SVD order.
The [callback guide](MULTIDATASET_EVALUATION.md) defines per-task deltas,
coverage, failure behavior, journal recovery and state preservation.

## Factors and checkpoints

All 84 original MLP factors from ticket016 are shared immutable inputs. The
runner checks original/unscaled provenance and exact target coverage. Fresh
independent gates start at 0.99. Cutoffs use the recorded extended version:
`g_i = sigmoid((c-i)/32)`, `c = C*sigmoid(b)`,
`c_init = 1024 + 32*logit(.99)`, and
`C = 1024 + 64*logit(.99)`. The last gate starts at 0.99.

`ReferencedFactors` saves only gate logits, small mapping buffers, the complete
gate manifest and each original factor's absolute path/byte hash. Loading
validates those identities and then uses the unchanged Qwen checkpoint loader.
Factors are never copied into every checkpoint. Moving a checkpoint requires
retaining access to those exact original files; this is intentional.

The standard Trainer checkpoint also retains optimizer, scheduler, RNG,
permutation/cursor, selection and LM stopping state. A resume must use the same
configuration, inputs and executed sources. Initial, final and selected gate
files remain separate from rotating periodic checkpoints.
The shared checkpoint's legacy `answer_tokens` counter stores valid next-token
targets for this objective; public diagnostics use `valid_targets_seen`.

`report_fineweb_gates.py --runs <completed-run> ... --output <new-report-root>`
audits raw example sums/counts, macro arithmetic, checkpoint selection/patience,
every seeded chunk window and the final data cursor. It verifies retained
artifact/source/factor hashes and exports per-task curves, fitting/LM curves and
initial/selected/final maps containing all 84 × 1,024 gates. The output retains
its exact reporting source and complete numeric summaries. Incomplete research
runs fail rather than producing a partial comparison.

## Execution

Reuse the compatible general environment with `uv run --no-sync`; do not
synchronize an environment used by running jobs. Use the existing pinned
Hugging Face cache and one process per assigned GPU. Store large results outside
Git under `/millcreek/home/sunil/nyu-artifacts/science-dl/ticket020`.

The bounded diagnostic invocation is:

```sh
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python train_fineweb_gates.py \
  --formulation independent --physical-gpu 0 \
  --microbatch-size 1 --profile-updates 10 --wandb-mode offline \
  --output /path/to/new/independent-profile
```

Use cutoff/GPU 1 for the other formulation. Export
`CUBLAS_WORKSPACE_CONFIG=:4096:8`, the pinned `HF_HOME`, `HF_HUB_OFFLINE=1`,
`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` and
`TOKENIZERS_PARALLELISM=false` before process startup.

The diagnostic uses Adam LR 0.03 and a declared cosine horizon of 1,000 updates,
but stops after 10–20 updates. It measures the full initial LM/downstream cost,
final LM change and selected-reload LM agreement. Five-update checkpoints permit
resume verification. Diagnostic learned gates are discarded; research runs
restart from the original near-open configuration. A measured research plan
must be reviewed before omitting `--profile-updates` to launch a longer run.
There is no arbitrary wall-clock cutoff.

For the declared research run, select an existing general environment and the
existing ignored tracking environment file before launching:

```sh
export UV_PROJECT_ENVIRONMENT=/path/to/existing/general/.venv
export PROJECT_ENV_FILE=/path/to/ignored/.env
CUDA_VISIBLE_DEVICES=0 uv run --no-sync --env-file "$PROJECT_ENV_FILE" \
  python train_fineweb_gates.py --formulation independent --physical-gpu 0 \
  --microbatch-size 4 --max-steps 1000 --learning-rate 0.03 \
  --lm-interval 100 --downstream-interval 250 --wandb-mode online \
  --output /path/to/new/independent-run
```

Repeat with cutoff/GPU 1 in a separate process. A resume adds
`--resume /path/to/run/checkpoint-<step>` with the same configuration and output
directory. The runner preserves the earlier report, optimizer/data state,
selection/patience, journal and online run identity. The external
`research-launch-v1.json` and `research-environment-v1.json` retain exact executed
commands, runtime paths and sanitized environment settings for this study.

The [declared research plan](experiments/fineweb-next-token/plan.json) uses
microbatch 4 and accumulation 16. Ten-update comparisons achieve about 6,000
valid targets/second with 14.73 GB allocated peak memory. Strict gradient/logit
flags remain in the external comparison records; separate behavioral controls
accept ordinary FP32 batching differences: maximum normalized gate difference
6.04e-5, full LM CE difference 3.44e-7, and zero changed predictions over 650
checked targets per formulation. Full initial downstream timing is 991–1,091
seconds, motivating the declared interval of 250 rather than 100. Neither
downstream scores nor a broader LR search informed these choices.

Both formulations' one-update checkpoint-5 resume replays reproduce all target
diagnostics exactly and preserve LM selection/stopping state and prior journal
records. Use `verify_fineweb_resume.py` to replay that check and
`verify_fineweb_batch.py` for the bounded batching comparison.
`diagnose_fineweb_batch.py` retains raw strict flags and measures their actual
gate/loss/prediction effects without optimizer updates.

The initial profiles retain offline W&B files and durable local metrics. Their
online launch was rejected before execution because automatic approval review
considered the private-research destination unauthorized. Following the owner's
clarification, a narrowly scoped connectivity check was approved and succeeded:
API host `https://api.forge.coreweave.com`, entity `sunildkumar-nyu`, project
`qwen-spectral-gates`, run `217uroy5`. Authentication and scalar upload work.
Use this established destination for subsequent online runs with the existing
ignored environment file; never print or commit credentials. Existing offline
profiles were neither restarted nor synchronized by that connectivity check.
