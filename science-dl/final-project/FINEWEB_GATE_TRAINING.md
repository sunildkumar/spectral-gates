# Generic-text gate fitting

`train_fineweb_gates.py` fits fresh independent gates or smooth cutoffs using
ordinary next-token cross-entropy on ticket017's prepared FineWeb training
partition. It reuses `GateTrainer`, its deterministic sampler, update-window
normalization, diagnostics, optimizer and resume machinery. No CounterFact
examples, downstream labels, teacher outputs or regularization enter training.

The experiments use reviewed ticket019 commit
`fad2645c3ae81bb2a4ee6eb6af64707c3e14872e` as execution provenance. The PR targets
`codex/ticket-019-multidataset-evaluation-callback`, integrating its current head
`8e32093f530d6c905d83f0530e8098a37fb171f4`. That update only clarifies merged
baseline provenance; runtime code and recorded experiment sources are unchanged.
Tickets 017/018 are merged into `main`; ticket 019 remains under review.
The unchanged [baseline artifact index](experiments/base-evaluation/artifacts.json)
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
independent gates default to 0.99; `--initial-gate` selects another uniform
interior value and records it in the manifest and run metadata. Cutoffs use the recorded extended version:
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

For a matched initialization comparison, `--first-pass` retains LM-only minimum
CE selection (including step zero) and diagnostic patience, but trains through
exactly one seeded data permutation. The scheduler horizon stays at
`--max-steps 1000`; the data endpoint is step 956, including the final 13 chunks.
Every window checks IDs and its valid-target denominator. Fresh optimizer
membership is checked, and ordinary identity-checked resume remains available.
The [0.5 comparison plan](experiments/fineweb-next-token/INITIALIZATION.md)
records the currently requested comparison.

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
microbatch 4 and accumulation 16, with LM/downstream intervals of 100/250.
Measured cost, strict numerical flags and accepted behavioral controls are in
the [verification report](experiments/fineweb-next-token/VERIFICATION.md).
Use `verify_fineweb_resume.py` for a one-update checkpoint-5 replay and
`verify_fineweb_batch.py` for the bounded batching comparison.
`diagnose_fineweb_batch.py` retains raw strict flags and measures their actual
gate/loss/prediction effects without optimizer updates.

Online tracking uses API host `https://api.forge.coreweave.com`, entity
`sunildkumar-nyu`, project `qwen-spectral-gates`, with the existing ignored
environment file. Never print or commit credentials. The verification report
retains the initial policy-review rejection, later successful connectivity check
and unchanged offline-profile evidence.

For the specifically requested independent step-400 continuation, use
`complete_fineweb_first_pass.py --parent <original-run> --output <new-directory>`.
It retains the original scheduler horizon and exact resume identity, checks
the unseen suffix and actual partial-window denominator, reuses verified
step-400 evaluations and records its separate control/source lineage.
Its bounded override ignores plateau stopping only for that continuation.
See the [continuation protocol and status](experiments/fineweb-next-token/CONTINUATION.md).
