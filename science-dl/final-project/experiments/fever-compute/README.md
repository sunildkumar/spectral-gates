# FEVER fitting and search compute

[Ticket 039](../../tickets/039-fever-fitting-search-compute.md) compares
independent spectral gates, two LoRA ranks, and greedy LASER composition on
Qwen3-0.6B Base, with full fine-tuning as a follow-up baseline. The dense
model and each method use the same FEVER scorer.

## Inputs and method

The split keeps the 1,964 previously assessed FEVER examples as a separately
held-out assessment role for this run. Of 13,086 processed examples, 2,617
form validation and 8,505 form fitting. Assignment is by group, with both
labels represented in every role. Validation is the nearest whole-group 20%
and uses the Ticket 022 seed and hash rule. The ordered membership and input
digests are recorded in `fever-split-v1.json`.

Each trained method uses Adam, a cosine schedule, 200 optimizer steps,
microbatch 8, and accumulation 16. The learning rates are 0.3 for gates and
0.001 for both LoRA ranks. The first two settings come from the existing
FEVER runs. Rank-8 reuses rank-1's setting with `alpha = rank` and scaling 1.
No learning-rate search is performed here. There are 86,016 independent gate
parameters, 344,064 rank-1 adapter parameters, and 2,752,512 rank-8 adapter
parameters. The shared model weights stay frozen.

LASER visits blocks 27 through 0 and `gate_proj`, `up_proj`, `down_proj`
within each block. Its seven increasing retained-rank fractions are scored
against the same incumbent within each matrix. It accepts a strictly better
validation result, resolving candidate ties by the declared rank order. The
accepted reductions carry into the next matrix. The stored candidate order is
the logical order, independent of the parallel workers' completion order.

## Compute accounting

The estimator reads executed linear, factorized-gate, and eager-attention
product shapes, including padding. It counts a multiply and an addition
separately. For a matrix product that autograd differentiates, each required
input or weight gradient adds an analogous product, so the frozen prefix
before the first trainable operation adds only forward FLOPs. Adam arithmetic
uses an estimate of 16 operations per trainable parameter and update.
Normalization, activation, softmax, and loss operations are omitted from the
analytical estimate. Test fixtures compare a small linear layer's hook counts
against a hand calculation.

LASER counts each trial's truncated matrix construction and common-scoring
forward passes. The estimate uses the reused, immutable SVD factors from
Ticket 016. Factor loading time is recorded separately, as is wall time.
Verification, diagnostics, worker synchronization, and distributed
re-materialization of accepted edits are outside the logical cost of the
search. Checkpoint evaluations and final testing are excluded from the
fitting/search axis for learned methods. The historical SVD and prior
learning-rate tuning are not billed to this ticket.

## Representative FLOP audit

The first full fitting update used the same 128 FEVER examples and microbatch
padding in all four learned methods. Replaying those batches with the
deterministic sampler, then counting Qwen's attention, MLP and vocabulary-head
products independently of the hooks, reproduced the logged forward and
backward arithmetic exactly. The backward calculation omits the frozen
prefix before the first trainable operation and only charges an input or a
weight gradient if that operand requires a gradient.

| Method | Forward FLOPs | Backward FLOPs | Estimated Adam FLOPs |
| --- | ---: | ---: | ---: |
| Independent gates | 6,387,932,463,104 | 6,347,082,432,512 | 1,376,256 |
| LoRA rank 1 | 5,573,340,299,264 | 5,496,341,921,792 | 5,505,024 |
| LoRA rank 8 | 5,595,690,696,704 | 5,540,909,678,592 | 44,040,192 |
| Full fine-tuning | 5,570,147,385,344 | 11,140,294,770,688 | 9,536,798,720 |

The corresponding records are under `full-v1/<method>/step-costs/001.json`
and `full-finetune-v3/full-finetune/step-costs/001.json`. These costs describe a fixed first
batch and are not averages across the run.

For the first LASER candidate, replaying the two candidate answers for each
of the 2,617 validation examples gave exactly 174,610,841,665,536 scoring
FLOPs. The rank approximation kept 10 components of a 3,072 by 1,024 matrix,
so scaling and multiplying the factors used
`3,072 × 10 + 2 × 3,072 × 1,024 × 10 = 62,945,280` FLOPs. Both independent
calculations match `full-v1/laser-compose/search/00/candidate-0.json`.

## Results

All four learned fits completed 200 optimizer updates with exactly matched
exposure. Each consumed 25,458 example presentations and 708,343 unpadded
input tokens in the same order. LASER evaluated all 588 candidates across
84 matrices and accepted 17 reductions. All five selected interventions
passed the runner's reload or exact recomposition check before test scoring.
The dense baseline scored 52.16% on validation and 52.29% on the historical
assessment.

| Method | Validation accuracy | Assessment accuracy | Mean TFLOPs per update or candidate | Total fitting or search PFLOPs |
| --- | ---: | ---: | ---: | ---: |
| Independent gates | 79.21% | 80.24% | 12.161 | 2.432 |
| LoRA rank 1 | 80.05% | 81.16% | 10.570 | 2.114 |
| LoRA rank 8 | 80.86% | 79.94% | 10.634 | 2.127 |
| Full fine-tuning | 79.48% | 80.40% | 15.968 | 3.194 |
| Composed LASER | 68.78% | 69.81% | 174.613 | 102.673 |

The selected steps were 200 for gates, 175 for rank-1 LoRA, and 60 for rank-8
LoRA. Rank-8 first crossed 80% validation accuracy at 0.537 PFLOPs and rank-1
did so at 0.739 PFLOPs. The observed gate and LASER checkpoints never reached
80%. Full fine-tuning likewise fell short of 80% on validation. It reached
its best validation score at step 150 (2.392 PFLOPs). LASER first observed its
final incumbent score at candidate 581, after 101.450 PFLOPs. Its 588 trials took 16.68 worker-hours in aggregate and the
coordinator logged 7.32 hours from factor setup through the verified result.

![FEVER validation accuracy across the full fitting and search budgets](fever-compute.png)

At checkpoints observed by each common budget, the best validation
accuracies were:

| Fitting or search PFLOPs | Independent gates | LoRA rank 1 | LoRA rank 8 | Full fine-tuning | Composed LASER |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 | 77.11% | 77.15% | 79.44% | 76.81% | 57.36% |
| 1.0 | 78.95% | 80.02% | 80.86% | 78.83% | 57.36% |
| 2.0 | 79.06% | 80.05% | 80.86% | 79.40% | 58.62% |

![FEVER validation accuracy within the shared fitting and search compute budget](fever-shared-compute-budget.png)

On this common FEVER split, both LoRA variants reached higher validation
accuracy than the gates and full fine-tuning at a 1 PFLOP budget. All four
learned methods surpassed LASER’s final validation accuracy under 2.5 PFLOPs.
Rank-1 LoRA had the highest assessment accuracy. These comparisons describe
one Qwen3 starting checkpoint, one fitted seed per learned method, and one
LASER matrix traversal. The test data were previously monitored.

The [machine-readable summary](summary.json) contains scores and the
available common budgets. The [verification record](verification.json)
binds each summary to the exact raw SHA-256 and records the original trace replay.
The [full fine-tuning verification](full-finetune-verification.json)
checks its 200 optimizer updates, three LR pilot traces, checkpoint digest,
and matched exposure of 25,458 examples and 708,343 unpadded tokens.

## Reproduction

Run from an immutable checkout with the project environment on the selected
GPU host. The shared artifacts are under
`/millcreek/home/sunil/nyu-artifacts/science-dl/ticket039`.
The FEVER driver accepts the original Ticket 022 contract via `--source`
and regenerates and checks the Ticket 039 split for every run. Use
`--method prepare` to publish a split, or the stage launcher for one
qualified GPU. The full run used source commit `8a0d4f8` and the archived
`launch-v4.sh` launcher. Its input and device pins are recorded in
`full-v1-launch-v1.json`. The launcher uses the verified Ticket 013 cache with the
pinned weights, the PEFT runtime, the PyArrow 19.0.1 overlay, the host/UUID
coordination lock, and the common batch and scoring settings.

Use the compact result and failure records to verify the required jobs.
The CPU-only plotting command reads each accepted method result and the
dense score from the run directory. To reproduce the five-method figure,
use a directory containing the four original arm directories and the
verified `full-finetune` arm. It also writes a table of common budgets.

```bash
cd science-dl/final-project
uv run --no-project python experiments/fever-compute/verify_complete.py \
  /path/to/ticket039/full-v1
uv run --locked --no-default-groups --group cpu python plot_fever_compute.py \
  /path/to/ticket039/full-v1 /path/to/fever-compute-output
```

## Full fine-tuning follow-up

The full fine-tuning baseline uses the same FP32 eager Qwen startup and
FEVER roles, answer-token objective, batch, example order, seeds, and
validation observations as the original learned methods. It optimizes all
596,049,920 unique model parameters with Adam. The tied input embedding and
LM head count as one parameter tensor. It keeps the verified validation
winner's complete weights and checks each reloaded tensor before scoring
assessment.

The validation-only LR search compares `3e-6`, `1e-5`, and `3e-5` on the
first 20 updates of the 200-step cosine schedule. It selects by best
observed validation accuracy, then validation answer cross-entropy, then
the lower LR. The one full fit restarts from the original weights at the
selected LR. The best pilot validation scores were 74.93%, 74.63%, and
52.16%, respectively. The third pilot selected step zero. The 60 pilot
updates cost 0.966 PFLOPs in total, recorded separately from the 3.194 PFLOPs
of the full fit. The full worker took 36.34 minutes including validation,
checkpoint verification, and final assessment. The curve excludes those evaluations and pilot
FLOPs, as well as the original methods’ historical tuning costs. Comparisons
use the same previously monitored FEVER assessment role.

The fitting FLOP estimate adds a backward product for each trainable
linear weight and each differentiated input. It includes both eager
attention gradients and the existing estimate of 16 Adam operations per
parameter per update. Embedding-gradient accumulation, normalization,
softmax, activations, and other non-matrix operations are outside the
product estimate. No activation recomputation is enabled.

The [follow-up runner](../../fever_full_finetune.py) consumes the same
`--source` and `--manifest` as the original runner, plus the original
`full-v1` path as `--reference`. Use `--pilot-index 0`, `1`, and `2` in
separate `pilot-0`, `pilot-1`, and `pilot-2` output directories under
`--pilot-root`. For the fresh fit, omit the pilot index and use a new
`full-finetune` output directory. Launch through a verified device lease
and the same environment and cache as the original arm. The
[verification script](verify_full_finetune.py) accepts the original run
and follow-up roots, then independently recovers the dense product counts
from the rank-dependent differences between the two historical LoRA
traces.

The completed worker used runner commit `0e5a591` over the immutable original
`8a0d4f8` source snapshot. The shared `full-finetune-v3` directory holds the
launcher, all three pilot reports, 200 step ledgers, and the verified selected
model. The earlier qualification attempts (`full-finetune-v1` and
`full-finetune-v2`) remain archived. They stopped before any optimizer update
on a checkpoint serialization error and a launcher shell error, respectively.
