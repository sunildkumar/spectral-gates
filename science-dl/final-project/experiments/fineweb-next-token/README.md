# FineWeb next-token gate fitting

The original plateau-stopped study below is preserved. The completed independent
first-pass continuation is [reported separately](CONTINUATION.md). Training,
stopping and cost statements below describe the original runs.

Fresh all-MLP gates trained only on generic FineWeb next-token CE improve both
measured LM validation and the frozen downstream macro score in this bounded
study. Independent gates show the larger gain. These are single-seed,
single-checkpoint results with task regressions, not evidence of uniform or
universal capability improvement.

| LM-selected model | Selected step | LM CE ↓ | CE Δ from base | Macro task score ↑ | Macro Δ (points) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unchanged base | — | 3.060711653 | — | 46.958243290 | — |
| Independent | 400 | 3.053203555 | -0.007508098 | 47.659442663 | +0.701199373 |
| Cutoff | 200 | 3.060466834 | -0.000244819 | 47.198324567 | +0.240081276 |

LM perplexity changes from **21.342740** to **21.183097 / 21.337516**.
Every LM event covers exactly 2,048 validation documents, 3,904 chunks and
1,430,285 targets. Macro score gives each of eight frozen primary tasks weight
1/8; TruthfulQA MC2 is probability mass. MC1 and pointwise remain separately
reported secondary variants with zero additional weight.

The gains are uneven. Independent improves Epistemic by 3.6 points, WikidataQA
by 2.5 and HotpotQA by 1.1, while TruthfulQA MC2 falls 1.4346, CounterFact falls
0.4561 and Bios Profession falls 0.2997. The cutoff result also includes
regressions. [Complete per-task/state tables and curves](RESULTS.md) retain all
primary and secondary outcomes. [Exact scalar trajectories](trajectory.jsonl)
and [exposure/cost results](results.json) preserve numeric precision.

## Interpretation and selection

Near-open initialization already raises macro score to 47.455507 / 47.036025,
while worsening LM CE relative to base. Fitting adds **0.203936 / 0.162299**
macro points beyond those initial gated models. The complete gain over base
therefore must not be attributed solely to fitting. Independent's monitored
macro peak is 47.729588 at step 250; the reported model is step 400 because LM
CE alone selects it. Cutoff's final step 300 is also distinct from its
LM-selected step 200.

Both runs stop under the predeclared patience rule: step zero is eligible;
minimum LM CE selects with earliest exact ties; an anchor resets only after at
least 0.1% relative CE improvement; three consecutive misses stop at or after
300 updates. Smaller improvements still replace the true best. Independent
stops at 400 with anchor step 100; cutoff stops at 300 with anchor step zero.
This is practical stopping under the declared rule, not a claim of mathematical
convergence. Neither downstream scores nor fitting-window loss control selection,
stopping or extensions. No extension was run.

## Method, exposure and cost

Use `Qwen/Qwen3-0.6B-Base@da87bfb608c14b7cf20ba1ce41287e8de496c0cd` in
FP32/eager/TF32-off mode. All 84 MLP matrices share ticket016's original frozen
factors: 86,016 independent logits or 84 cutoff logits. Starts are fresh at
independent g=0.99 or the versioned temperature-32 cutoff whose last gate is
0.99. No learned CounterFact gates, teacher loss, regularization, task mixture,
RL or backbone/bias/factor updates are used.

The available training sample contains 32,768 documents, 61,133 chunks and
22,284,357 targets. Context is 512 with document-only chunks, one-token overlap,
short remainders and scored real EOS. Adam uses LR 0.03, cosine horizon 1,000,
zero weight decay/clipping/warmup, and seeds 11/13/17 for initialization,
training and chunk shuffle. Microbatch 4 × accumulation 16 gives 64 chunks per
update; gradients use actual valid targets across each complete window. LM is
measured every 100 updates; downstream every 250, final and selected reload.

| Formulation | Updates trained / selected | Documents touched | Targets trained / at selection | Target epochs trained | Scientific process minutes | Allocated peak GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Independent | 400 / 400 | 17,977 | 9,326,112 / 9,326,112 | 0.418505 | 109.30 | 14.731 |
| Cutoff | 300 / 200 | 14,404 | 6,991,293 / 4,665,844 | 0.313731 | 110.77 | 14.729 |

Documents touched can be only partly exposed because chunks are shuffled.
The runs execute concurrently on physical GPU 0/1 and consume **3.668 allocated
GPU-hours** in total, including setup, training and evaluation and excluding
final W&B upload. Peak reserved memory is 16.129 / 16.138 GB. The separately
retained pilots process 513,135 training targets per formulation, including
repeats; all pilot optimizer/gate state is discarded. Both GPUs are released.

## Verification, artifacts and limits

All **398 local CPU tests and 11 subtests pass**. Direct causal CE and native
loss agree; unequal-length/EOS/padding and partial-window accumulated updates
are verified. Both pretrained formulations have finite all-target learning,
gate-only optimizer membership, frozen-state integrity and save/reload/resume
evidence. Same-batch resume reproduces all 509 / 593 scalar diagnostics exactly.
Selected reload reproduces each selected LM CE exactly. The final CPU audit
independently checks every raw output hash, row sum/count, macro calculation,
LM minimum/ties/patience, seeded chunk/target window, final cursor and source/
factor identity. All six final figures were visually inspected.

Strict reconstruction and changed-batch floating-point flags are retained,
with separate accepted behavioral controls; see
[verification and numerical evidence](VERIFICATION.md). The original criteria,
failed raw flags and serialization-repair history remain available. The
[runner guide](../../FINEWEB_GATE_TRAINING.md) and [declared plan](plan.json)
define reproduction and API contracts. [artifacts.json](artifacts.json) binds
checkpoints, exact original factors, complete gate profiles, raw predictions,
logs, source snapshots and earlier evidence under
`/millcreek/home/sunil/nyu-artifacts/science-dl/ticket020`.

Online W&B runs: [independent](https://forge.coreweave.com/wandb/sunildkumar-nyu/qwen-spectral-gates/runs/4a4oo1p1)
and [cutoff](https://forge.coreweave.com/wandb/sunildkumar-nyu/qwen-spectral-gates/runs/q40cclh8).
Durable local records remain authoritative; initial offline profiles were not
synchronized automatically.

The sample is a bounded convenience sample; one model, basis and training seed
limit generalization. The LM holdout selects checkpoints and supported pilot
stability checks, so it is validation rather than an untouched test. Downstream
protocols are frozen but repeatedly monitored and have historical task-access
caveats. Exact document separation cannot establish pretraining purity or rule
out benchmark overlap. Different parameter counts and stopping exposures also
limit interpretation of differences between gate families. No reserved final
test examples were decoded or scored.

This work stacks on reviewed 019 head
`fad2645c3ae81bb2a4ee6eb6af64707c3e14872e`; scientific execution uses committed
source `b4a9448030a144e606bbbd76269cc63fd15b2deb`. PR base remains
`codex/ticket-019-multidataset-evaluation-callback`. The study is complete and
awaiting review; nothing is merged.
