# Science of Deep Learning final project

[Final deliverables plan and ICLR blog archive analysis](FINAL_DELIVERABLES.md)
cover the presentation, written report, and code submission.

[Spectral-gating module interface, checkpoints, tests, and CI](SPECTRAL_GATING.md)
document the implementation of ticket 002 and the ticket-003 independent
numerical audit of the spectral-gating module.

[Proposal Markdown](PROPOSAL.md) — written by the owner; agents assist with advising,
review, and administrative or formatting work.

The owner has submitted the proposal, including methodology and evaluation.
The [LaTeX source](PROPOSAL.tex) and [rendered PDF](PROPOSAL.pdf) contain its
submission layout and formatted citations. Markdown remains editable; later
edits require explicitly refreshing the LaTeX/PDF. The visualization was
intentionally removed from the LaTeX submission version.

Rebuild the PDF from its LaTeX source at the repository root:

```sh
make latex TEX_FILE=science-dl/final-project/PROPOSAL.tex
cp .build/latex/science-dl/final-project/PROPOSAL.pdf science-dl/final-project/PROPOSAL.pdf
```

Start with [the research context](RESEARCH_CONTEXT.md), the owner's handoff on
differentiable spectral gates for LASER. It preserves the proposed direction,
hypotheses, methodological options, related work, and unresolved choices; it is
not an approved experimental plan.

[Review the research context as a PDF](RESEARCH_CONTEXT.pdf).

Agent instructions are in [AGENTS.md](AGENTS.md).
The [agent orchestration runbook](ORCHESTRATION.md) covers remote conversation
discovery, resource handoffs, and dependent ticket worktrees.

## Implementation status

The [matrix-identity follow-up](experiments/matrix-identity/results.md) jointly
displays all 672 independent-gate interventions as separate 1024-component
observations. Its [hover viewer](experiments/matrix-identity/index.html) compares
matrix/task labels and t-SNE settings, while exact distances quantify matrix
similarity across tasks. Original vectors and identities remain intact.

Ticket 026's [fixed-matrix intervention geometry](experiments/intervention-geometry/results.md)
compares all 28 layers, three MLP projections and two gate families, using the
eight selected task checkpoints from Ticket 025. Its
[complete figure navigator](experiments/intervention-geometry/index.html) covers
168 comparisons and 336 raw/pattern views, with exact distances and projection
fidelity beside each PCA. The analysis is CPU-only; no new fitting or evaluation.

Ticket 023's [eight-task campaign](experiments/gates/supervised-campaign/README.md)
joins the reviewed supervised runner and task contracts. CPU integration and
bounded 3090 qualification pass; the sixteen fits remain incomplete.

As of October 24, 2026, tickets 002–005 are complete and merged: reusable gate
modules, their independent numerical audit, the trained MNIST reference, and
controlled gate-recovery checks. Ticket 001's LASER port and validation are
merged; its [588-candidate calibration search and selection](experiments/laser/runs/2026-10-24-qwen3-0.6b-counterfact/README.md)
are complete, with [three reproducible figures](experiments/laser/figures/README.md).
Held-out evaluation remains unrun.

The [ticket index](tickets/README.md) records status, evidence, and dependencies,
including tickets 006–012 for Qwen integration and the first gate-training
experiment. Preliminary calibration improvements are not held-out results.

Ticket 013's [layer-27 up_proj comparison](experiments/gates/task-learning/second-matrix/README.md)
is complete and merged: independent gates achieve 27.71% validation
accuracy; learned cutoff achieves 19.88%. Its
[artifact index](experiments/gates/task-learning/second-matrix/artifacts.json)
retains factors/checkpoints for the composition and joint-learning
tickets. Validation belongs to the historical matrix-selection pool; final
test evaluation remains deferred.

Ticket 014's [composition without retraining](experiments/gates/task-learning/composition/README.md)
is complete and merged: both pairs improve validation CE and accuracy
over their singles, reaching 31.13% for independent gates and 21.02% for cutoffs.
Verified combined artifacts are retained for
[015: joint two-matrix learning](tickets/015-joint-two-matrix-gate-learning.md).
Its [completed comparison](experiments/gates/task-learning/joint/README.md)
reaches 32.04%/21.51% validation accuracy for independent gates/cutoffs,
improving on the unchanged pairs. Scientific checks, fresh checkpoint replay,
standalone controls, W&B tracking and gate RMSE are recorded; the study is merged.
The pilot planned as 012 is superseded by 011. Final test remains unscored.

Ticket 016's [all-MLP study](experiments/gates/task-learning/all-mlp/README.md)
fits all 84 MLP matrices with near-open initialization and reusable validation
monitoring. Fitting-selected independent/cutoff gates reach **48.19%/25.92%**
validation accuracy. Independent fitting stops at the owner's request after
1,500 updates; cutoff reaches its fitting-loss plateau at 1,000. The report
distinguishes the earlier 51.50% monitored peak from fitting-only selection,
records the failed subsequent extension and its startup correction, and
preserves verification, figures, full gate trajectories and factor provenance.
This work awaits PR review; final test remains unscored.

[CounterFact fitting/validation data and answer-only batches](experiments/gates/README.md)
provide the ticket-007 shared manifest and interfaces for 008–012.

[One-batch task-fitting verification](experiments/gates/task-learning/README.md)
records ticket 011's preserved strict fidelity flags, accepted FP32 roundoff,
and base/LASER scoring parity. Fitting and cutoff learning-rate comparisons
use the same 24 examples; lr 0.3 improves CE substantially more, with lower
generation accuracy than its initialization. A ten-point loss scan over all
10,518 fitting examples finds the lowest sampled loss at cutoff 512. Validation
scoring on 2,631 examples also favors 512 for CE but 922.5 for accuracy; the
report records the historical matrix-selection access caveat.
Full-data single-cutoff training subsequently reaches cutoff 513.72 and CE
6.069935 after 200 Adam updates, matching the scanned minimum. Both scheduled
full-fitting evaluations meet the declared loss criterion; frozen-state checks
pass. Final validation accuracy is 501/2631 (19.04%).
The subsequent [independent-gate study](experiments/gates/task-learning/independent-full/README.md)
trains all 1,024 gates on the same fitting data. LR/initialization comparisons
reach fitting CE 5.332181 and validation accuracy 681/2631 (25.88%), versus
480/2631 (18.24%) for the base. All four training runs pass finite-gradient,
frozen-state, partition and checkpoint checks.

[Gate training](GATE_TRAINING.md) documents ticket 008's Trainer objectives,
token-weighted accumulation, gate-only checkpoint/resume and validation hook.

[Shared supervised fitting](SUPERVISED_TRAINING.md) adds task-configured primary
scores, a separate supervised validation-CE tie-break and resumable stopping in
fitting-data exposure. The [procedure audit](experiments/gates/supervised-audit/README.md)
measures microbatch throughput, evaluation/checkpoint overhead and bounded
CounterFact pilots before the eight-task campaign.

[Shared CounterFact evaluation](GATE_EVALUATION.md) evaluates base, one fixed
LASER matrix, and saved/in-memory gates on explicit validated partitions.
Its validation callable returns scalar metrics to the training runner, which
owns checkpoint selection. Final test evaluation uses a separate explicit command.

[Downstream evaluation and FineWeb LM preparation](EVALUATION_SUITE.md) defines
the eight frozen task protocols, complete processed pools and grouped monitoring
subsets, shared likelihood/generation scoring, and document-isolated next-token
batches. [Preparation evidence](experiments/evaluation-suite/README.md) records
source identities, actual coverage/storage and CPU checks; base-model suite
measurements remain separate.

[Fixed base-model evaluation](BASE_EVALUATION.md) documents the frozen macro
task score, reusable next-token LM evaluator, immutable baseline outputs and
verification commands. [Baseline evidence](experiments/base-evaluation/README.md)
records the task and LM measurements for callback reuse.

[Supervised task contracts](SUPERVISED_TASKS.md) define one gold-response adapter,
grouped fitting/selection/assessment roles and the common transfer exclusions for
all eight tasks. [Preparation evidence](experiments/supervised-tasks/README.md)
records exact counts, literal tokenized examples and the matched baseline
reuse/missing plan for the supervised gates and LoRA campaigns.

[Training-time multidataset evaluation](MULTIDATASET_EVALUATION.md) extends the
shared validation callback with independent LM/downstream cadence, frozen
baseline deltas, complete-suite macro scores, durable retry/resume and existing
W&B tracking. [Callback verification](experiments/multidataset-evaluation/README.md)
separates CPU integration and pretrained subset smoke evidence from scientific
gate training. Downstream results remain diagnostic; 020 selects using LM CE.

[Qwen controlled recovery](QWEN_RECOVERY.md) documents the fixed FineWeb sample,
saved-basis teachers, bounded target caches and layer/logit matching protocol.

## Python environments

Maintain **two environments**: `.venv` for all general work, including gate
training, and `.venv-laser` for the original LASER implementation. Both are
ignored by Git and share one uv lockfile. Do not create ticket-specific
environments or synchronize another experiment's environment.

Ordinary `uv sync --locked` / `uv run --locked ...` select `cuda` and `dev`:
PyTorch **2.14.1+cu126** and Transformers **5.20.2** on Linux/Windows (PyPI Torch
on macOS). The CUDA 12.6 build preserves compatibility with this host's driver.
Hide GPUs for CPU fixture tests with `CUDA_VISIBLE_DEVICES=''`.

CPU-only CI uses the alternative `cpu` group (PyTorch **2.14.1+cpu**, same
Transformers) in its ordinary `.venv`:

```sh
uv sync --locked --no-default-groups --group cpu --group dev
CUDA_VISIBLE_DEVICES='' uv run --locked --no-default-groups --group cpu --group dev pytest -q
```

Repeat those flags for commands in a CPU-only installation. Do not switch
dependency groups while a process is using the environment.

LASER uses `UV_PROJECT_ENVIRONMENT="$PWD/.venv-laser"` and
`--no-default-groups --group laser`, retaining PyTorch **2.8.0+cu126**,
Transformers **4.57.6**, and their compatible dependencies.
The no-argument search script selects this environment
and group automatically; [LASER commands](experiments/laser/README.md#commands)
show the equivalent invocation. Add `--group dev` for LASER pytest/Ruff.
The `cpu`, `cuda`, and `laser` groups are mutually exclusive installation choices,
not three environments. GPU access still requires authorization; ticket 008 uses
physical GPU 1 only.

The [LASER baseline protocol and commands](experiments/laser/README.md) record
the agreed Qwen port, original ordered 20%/80% split, and smoke-test checkpoint.
The owner has proceeded beyond the smoke-test checkpoint and is running the
calibration sweep; older smoke reports describe the earlier execution stage.
The [parallel search runner](experiments/laser/PARALLEL.md) distributes the
588-candidate MLP grid across the GPUs visible at invocation and supports resuming
completed candidates with a different device count.

The [LASER paper archive](papers/laser/README.md) contains the original versioned
PDF and a page-marked text extraction for agent reading and search.

The [Qwen3 gate-scaling analysis](analysis/gate-scaling/README.md) plots the number
of spectral gate parameters against model size, with exact counts and reproducible
calculations from official configurations.

[MNIST trained reference](MNIST_REFERENCE.md) documents ticket 004, its reproducible
CPU runner, best validation checkpoint, and the loading interface for ticket 005.

[Controlled gate recovery](GATE_RECOVERY.md) documents ticket 005: the
frozen-backbone protocol that recovers known independent and cutoff gate targets
on synthetic fixtures and inside the MNIST reference, with W&B recovery curves.

[Qwen spectral gates](QWEN_GATES.md) explains how to select MLP projections, train
their gate parameters, reuse SVD factors, save checkpoints, and restore the base
model. The [reconstruction report](experiments/qwen-gates/README.md) records CPU
and pretrained GPU checks. Valid-token outputs passed; the padding-only logit
discrepancy is accepted for objectives that exclude those positions.
