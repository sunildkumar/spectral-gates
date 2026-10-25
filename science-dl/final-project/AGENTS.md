# Science of Deep Learning final project

Before planning, implementing, or running project work, read
[RESEARCH_CONTEXT.md](RESEARCH_CONTEXT.md) for the owner's research handoff,
selected scope, hypotheses, related work, interpretation limits, and open decisions.

The handoff records exploratory ideas, not an approved proposal or experimental
plan. Do not treat its candidates or suggested analyses as settled decisions or
authorization to run experiments. Follow the owner's subsequent instructions and
record agreed decisions separately, with links from the README, as the project develops.

Root repository instructions also apply.

## Python execution and one-off dependencies

uv is already installed. Use `uv run`, not bare system `python` or standalone
`pip`, for project scripts and checks. A missing import may mean the command used
the wrong environment, not that the project lacks the dependency.

From `science-dl/final-project`, the default `.venv` uses the locked `cpu` and
`dev` groups:

```sh
uv run --locked python -c "import torch; print(torch.__version__)"
uv run --locked pytest -q
```

For a one-off script that needs an additional package, use `--with` to supply it
for that invocation without editing `pyproject.toml` or `uv.lock`. Replace
`your_script.py` with the actual script path:

```sh
uv run --locked --with pypdf python your_script.py
uv run --locked --with "pypdf==6.1.1" python your_script.py
```

Record the package/version in reproducible commands. For maintained project
code, declare required dependencies with `uv add` (or `uv add --group dev` for
development tools) and commit both dependency files. Do not use `--with` to
silently override the project's validated PyTorch/Transformers versions.

LASER's CUDA runtime uses the separate `.venv-laser` and mutually exclusive
`laser` group. From the project directory:

```sh
UV_PROJECT_ENVIRONMENT="$PWD/.venv-laser" \
uv run --locked --no-default-groups --group laser python your_script.py
```

Add `--group dev` for CUDA-environment tests, or `--with <package>` for a one-off
extra. Never synchronize the default CPU groups into `.venv-laser` or select
both PyTorch groups together. From the repository root, use
`--project science-dl/final-project` and adjust script/environment paths.
See [the environment overview](README.md#python-environments) and
[LASER commands](experiments/laser/README.md#commands) for full setup.
These examples explain environment selection; they do not authorize GPU runs.

## Proposal authorship

The owner writes the proposal's substantive content in [PROPOSAL.md](PROPOSAL.md).
Agents may advise, brainstorm in chat, audit, and perform administrative work, but
must not draft or rewrite proposal prose. Preserve the owner's wording when
performing requested formatting or later LaTeX typesetting. The final proposal
must fit within 1–2 PDF pages. Do not render or typeset it before the owner asks.

For LASER source evidence, use the local [paper archive](papers/laser/README.md).
Search its page-marked text to find passages, and verify equations, figures, and
numerical or tabular claims against the corresponding original PDF pages.
