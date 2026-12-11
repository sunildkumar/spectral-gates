# FEVER fitting and search compute

[Ticket 039](../../tickets/039-fever-fitting-search-compute.md) compares
independent spectral gates, two LoRA ranks, and greedy LASER composition on
Qwen3-0.6B Base. The dense model and each method use the same FEVER scorer.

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
padding in all three learned methods. Replaying those batches with the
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

The corresponding records are under
`full-v1/<method>/step-costs/001.json`. These costs describe a fixed first
batch and are not averages across the run.

For the first LASER candidate, replaying the two candidate answers for each
of the 2,617 validation examples gave exactly 174,610,841,665,536 scoring
FLOPs. The rank approximation kept 10 components of a 3,072 by 1,024 matrix,
so scaling and multiplying the factors used
`3,072 × 10 + 2 × 3,072 × 1,024 × 10 = 62,945,280` FLOPs. Both independent
calculations match `full-v1/laser-compose/search/00/candidate-0.json`.

## Verified learned fits and early shared budgets

All three learned fits completed 200 optimizer updates. Each consumed 25,458
example presentations and 708,343 unpadded input tokens in the same order.
The selected checkpoints passed frozen-state, reload, and held-out scoring
checks. The dense baseline scored 52.16% on the shared validation set and
52.29% on the historical assessment.

| Method | Selected step | Validation accuracy | Assessment accuracy | Mean TFLOPs per update | Total fitting PFLOPs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent gates | 200 | 79.21% | 80.24% | 12.161 | 2.432 |
| LoRA rank 1 | 175 | 80.05% | 81.16% | 10.570 | 2.114 |
| LoRA rank 8 | 60 | 80.86% | 79.94% | 10.634 | 2.127 |

At checkpoints observed by each budget, the best validation accuracies were:

| Fitting or search PFLOPs | Independent gates | LoRA rank 1 | LoRA rank 8 | Composed LASER prefix |
| ---: | ---: | ---: | ---: | ---: |
| 0.5 | 77.11% | 77.15% | 79.44% | 57.36% |
| 1.0 | 78.95% | 80.02% | 80.86% | 57.36% |
| 2.0 | 79.06% | 80.05% | 80.86% | 58.62% |

Rank-8 first exceeded 80% validation accuracy at 0.537 PFLOPs, followed by
rank-1 at 0.739 PFLOPs. Gates did not reach 80% at the observed checkpoints.
The rank-1 selection had the highest observed assessment accuracy among the
three learned fits. These are individual fitted seeds and the assessment
has been used historically. No significance claim is made. The LASER column
uses its emitted, ordered prefix only. The full search and final LASER
assessment are still running.

The raw summaries are `full-v1/<method>/result.json` under the shared artifact
root. Their SHA-256 digests are:

| Method | Result SHA-256 |
| --- | --- |
| Independent gates | `e4e72a16ce99255512dc8068b1cff23993ff566109c98322ae880039bd6d0969` |
| LoRA rank 1 | `be6b570f9f6cca2d92910d8d9de7b4cb2ea16d5f862d49b82bac8fd45b36ceb5` |
| LoRA rank 8 | `0f33e2aecc042d409fef9f348c14fbbc05622615abd547e7c6786e22b708b041` |

## Reproduction

Run from an immutable checkout with the project environment on the selected
GPU host. The shared artifacts are under
`/millcreek/home/sunil/nyu-artifacts/science-dl/ticket039`.
The FEVER driver accepts the original Ticket 022 contract via `--source`
and regenerates and checks the Ticket 039 split for every run. Use
`--method prepare` to publish a split, or the stage launcher for one
qualified GPU. The launcher sets the verified Ticket 013 cache with the
pinned weights, the PEFT runtime, the PyArrow 19.0.1 overlay, the host/UUID
coordination lock, and the common batch and scoring settings.

Use the compact result and failure records to verify the required jobs.
The CPU-only plotting command reads the four accepted method results and
the dense score from the run directory. It also writes a common-budget
table and selects only the overlap covered by all methods.

```bash
cd science-dl/final-project
uv run --locked --no-default-groups --group cpu python plot_fever_compute.py \
  /path/to/ticket039/full-v1 /path/to/fever-compute-output
```
