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

Tickets 002–011 are merged. The LASER baseline's
[588-candidate calibration search](experiments/laser/runs/2026-10-24-qwen3-0.6b-counterfact/README.md)
is complete; its final-test evaluation remains unrun.

Ticket 011 extended the tiny-batch check to all 10,518 fitting prompts.
Its selected **Run 3 (`run03-lr03`), step 1,000** learns 1,024 gates in layer 26
`down_proj` and reaches **25.88% validation accuracy**, versus 18.24% for the base
and 21.70% for the original LASER accuracy winner on the same 2,631 prompts.
See the [matched comparison and scope](experiments/gates/task-learning/README.md#comparison-with-the-laser-search-winner)
and [detailed independent-gate study](experiments/gates/task-learning/independent-full/README.md).
Validation facts are held out from gate fitting but were included in historical
matrix selection. The reserved final test remains unscored.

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

## Interfaces and evidence

| Area | Maintained guide | Recorded results |
| --- | --- | --- |
| Standalone gates and numerical audit | [Module interface](SPECTRAL_GATING.md) | [Controlled MNIST/synthetic recovery](GATE_RECOVERY.md), [MNIST reference](MNIST_REFERENCE.md) |
| Qwen integration and saved factors | [Qwen gates](QWEN_GATES.md) | [Reconstruction checks](experiments/qwen-gates/README.md) |
| Data and answer-only batches | [CounterFact manifest and splits](experiments/gates/README.md) | [Persisted assignments](experiments/gates/data/counterfact-split-v1.json) |
| Gate-only optimization and checkpoints | [Training runner](GATE_TRAINING.md) | [Runner verification](experiments/gates/verification-ticket008/README.md) |
| Consistent base/LASER/gate scoring | [Evaluation](GATE_EVALUATION.md) | [Scoring parity](experiments/gate-evaluation/README.md) |
| Known-target Qwen recovery | [Recovery protocol and commands](QWEN_RECOVERY.md) | [Learnability assessment and individual failures](experiments/gates/recovery-ticket010/README.md) |
| Task learning | [Ticket 011 report](experiments/gates/task-learning/README.md) | [Independent-gate runs and controls](experiments/gates/task-learning/independent-full/README.md) |
| LASER baseline | [Protocol and commands](experiments/laser/README.md), [parallel runner](experiments/laser/PARALLEL.md) | [Completed search](experiments/laser/runs/2026-10-24-qwen3-0.6b-counterfact/README.md), [figures](experiments/laser/figures/README.md) |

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

[Model-configured scaling](SCALING.md) documents the versioned model/factor
manifest, shared supervised and transfer workers, configuration examples and
bounded old/new 0.6B regression. Actual-model qualification and independent
launch reviews remain separate evidence gates.

[Qwen3-1.7B common-assessment transfer](experiments/scaling/1.7b-transfer/README.md)
records the audited 192-cell matrices, scoped controls, paired intervals and
immutable source/execution provenance.

[Training-time multidataset evaluation](MULTIDATASET_EVALUATION.md) extends the
shared validation callback with independent LM/downstream cadence, frozen
baseline deltas, complete-suite macro scores, durable retry/resume and existing
W&B tracking. [Callback verification](experiments/multidataset-evaluation/README.md)
separates CPU integration and pretrained subset smoke evidence from scientific
gate training. Downstream results remain diagnostic; 020 selects using LM CE.

[Qwen controlled recovery](QWEN_RECOVERY.md) documents the fixed FineWeb sample,
saved-basis teachers, bounded target caches and layer/logit matching protocol.

Original strict reconstruction flags remain in the reports. Use the current
[numerical fidelity policy](AGENTS.md#numerical-fidelity-allows-documented-roundoff)
to distinguish accepted FP32 roundoff from unresolved defects.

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
not three environments. GPU access follows the current owner-approved allocation
and [shared-server compute guidance](AGENTS.md#experiment-compute-budgets); historical
run assignments are not standing reservations.

## Reading and analysis

- [LASER paper archive](papers/laser/README.md): original versioned PDF and
  page-marked text for agent reading/search.
- [Qwen3 gate-scaling analysis](analysis/gate-scaling/README.md): parameter counts
  across model sizes, with plots and reproducible configuration-based arithmetic.
