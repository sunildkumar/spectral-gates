# Science of Deep Learning final project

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

The [ticket index](tickets/README.md) owns status and dependencies. Ticket 012's
pilot was covered by 011's full-data extensions. Next are
[013: second-matrix learning](tickets/013-second-matrix-gate-learning.md),
[014: combining separately trained interventions](tickets/014-combine-independent-interventions.md),
and [015: joint two-matrix learning](tickets/015-joint-two-matrix-gate-learning.md).
Both gate formulations remain in scope; creating a ticket does not launch a run.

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
