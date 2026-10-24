# Science of Deep Learning final project

[Spectral-gating module interface, checkpoints, tests, and CI](SPECTRAL_GATING.md)
document the implementation of ticket 002 and the ticket-003 independent
numerical audit of the spectral-gating module.

[Proposal draft](PROPOSAL.md) — written by the owner; agents assist with advising,
review, and administrative or formatting work.

The current [LaTeX review copy](PROPOSAL.tex) and [rendered PDF](PROPOSAL.pdf)
preserve the draft's substantive wording, with formatted citations. Markdown remains
the editable draft; the LaTeX and PDF are snapshots and must be refreshed after
subsequent edits. Methodology and evaluation are not yet written.

Rebuild the review copy from its LaTeX source at the repository root:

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

## Python environments

The shared uv lockfile contains two mutually exclusive PyTorch groups. Ordinary
`uv sync --locked` / `uv run --locked ...` use the default `cpu` and `dev` groups,
preserving the spectral-gating, MNIST, and CI workflows. Linux/Windows CPU builds
come from the official PyTorch CPU index; macOS uses PyPI.

The default environment is `.venv`. LASER has its own `.venv-laser`, selected
with `UV_PROJECT_ENVIRONMENT` and `--no-default-groups --group laser`, containing
the validated PyTorch 2.8.0+cu126 runtime. The no-argument search script selects
both automatically; the [LASER commands](experiments/laser/README.md#commands)
show the equivalent invocation. Add `--group dev` when running pytest or Ruff
in the LASER environment. Both environments are ignored by Git and share the
lockfile; project commands and search commands do not replace each other's
PyTorch installation. Do not select both PyTorch groups in one environment.

The [LASER baseline protocol and commands](experiments/laser/README.md) record
the agreed Qwen port, original ordered 20%/80% split, and smoke-test checkpoint.
The full sweep remains pending owner review of the smoke test.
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
