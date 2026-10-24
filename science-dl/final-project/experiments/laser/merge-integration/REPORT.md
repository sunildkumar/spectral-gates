# Integration with main and separate uv environments

PR 53 incorporates main's completed spectral-gating, independent correctness,
and MNIST work. Merge conflicts in `pyproject.toml`, `uv.lock`, and the ticket
index are resolved without dropping those implementations or ticket statuses.
The existing main workflow and its module/test sources are preserved.

## Environment selection

One uv project and lockfile describe two mutually exclusive dependency groups:

| Use | Environment | PyTorch |
| --- | --- | --- |
| Normal project commands and CI | `.venv` | 2.14.1+cpu on this Linux host |
| LASER reproduction/search | `.venv-laser` | 2.8.0+cu126 |

The default groups are `cpu` and `dev`, preserving main's CPU workflow.
LASER commands select `--no-default-groups --group laser` and set
`UV_PROJECT_ENVIRONMENT` to the separate environment. The no-argument Bash
launcher handles both automatically. Manual documented commands scope that
environment setting to the command, leaving the parent shell unchanged.
Both environments are ignored by Git. Selecting both PyTorch groups at once is
rejected by uv.

The common dependencies retain LASER's validated Transformers 4.57.6,
tokenizers 0.22.2, huggingface-hub 0.36.2, and NumPy 2.5.4. Main's W&B dependency,
pytest/Ruff development tools, and project configuration are retained.

## Cold-start allocator check

A fresh, otherwise identical CUDA environment exposed an additional memory
fragmentation case on the 171-token calibration example. With the default
allocator, the two-batch cold-start probe could not allocate the 12.39 GiB
vocabulary output despite having substantially less live tensor memory.

The search launcher now selects
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before CUDA initialization.
The Bash launcher sets it explicitly, and direct Python launchers default to
the same setting. Run configuration and worker metadata record it. This changes
allocation policy, not the model arithmetic, batch size, precision, scoring,
input order, or rank grid.

In the isolated environment, GPU 0 evaluated calibration indices `[4352, 4608)`
at batch 128 for both the unchanged model and the layer-27 gate projection at
90% retained rank. All 512 output rows, including losses, matched the previous
validated outputs byte-for-byte. Single-matrix targeting and exact restoration
passed. Peak allocation was about **14.76 GiB**, with about **14.97 GiB reserved**.
See [laser-runtime.json](laser-runtime.json).

## Checks

- The combined project suite passes in the normal CPU environment: **75 tests**.
- The same suite passes in `.venv-laser`: **75 tests**, with only GPU 0 exposed.
- Ruff checks and formatting pass for the maintained modules and all project tests.
  The LASER test files were formatted to satisfy the merged CI configuration;
  unchanged upstream LASER files were not reformatted.
- The shared lockfile passes `uv lock --check --offline`.
- A mock invocation confirms the no-argument Bash launcher selects the isolated
  LASER environment, the CUDA group, and batch 128 without starting a search.
- Main's workflow, module implementations, MNIST reference data, and existing
  module/MNIST test sources have no differences from the fetched main versions.

Logs and runtime records are preserved alongside this report. The previous
full-calibration timing-based estimates remain planning estimates:
**17.1 hours / 8.6 hours / 3.5 hours** on one/two/five RTX 4090s.
The multi-GPU figures are extrapolations. No full search, held-out test evaluation,
training, or merge into main was performed during integration.
