# MNIST trained reference (ticket 004)

W&B owns experiment metrics, learning curves, configuration, software/data
provenance, and runtime summaries. The
[verified reference run](https://forge.coreweave.com/wandb/sunildkumar-nyu/mnist-gate-recovery/runs/1u8s0inr)
reached **97.10% validation accuracy**, cross-entropy **0.0987157**, at epoch 4.
The owner confirmed the dashboard looks correct. Epoch 5 reached 97.05%; the
saved model is the best validation checkpoint. The official test set is untouched.

## Agreed experiment

- `Flatten → fc1: Linear(784,128) → ReLU → fc2: Linear(128,10)`; biases retained,
  no dropout, `fc1` is ticket 005's replacement target.
- Float32 input `(pixel / 255.0 - 0.1307) / 0.3081`; no augmentation.
- Random 50,000/10,000 split of MNIST's official training data; split seed
  20261023, model seed 42, shuffle seed 43. Exact indices are saved.
- Adam at 0.001 with PyTorch defaults, batch size 128 (retain final partial batch),
  five epochs, no scheduler. Select highest validation accuracy, earliest epoch
  on ties. Adequacy requires ≥95%; discuss any miss before extending the budget.
- CPU, one intra-op thread, deterministic algorithms, zero loader workers.
  Repeatability is scoped to the recorded software/hardware settings.

## Run and evaluate

From the repository root, copy the project's `.env.example` to `.env` and enter
credentials locally. In an isolated worktree, use the main checkout's existing
`.env` path instead. The academic team is `sunildkumar-nyu`; the organization
ending in `-org` is not a logging entity. `WANDB_BASE_URL` selects the Forge
endpoint. `.env` files are ignored; never commit them or paste their contents.
The runner loads no secrets itself: `uv --env-file` loads them explicitly.

```sh
uv sync --project science-dl/final-project --locked

uv run --project science-dl/final-project \
  --env-file science-dl/final-project/.env \
  science-dl/final-project/mnist_reference.py train \
  --data-dir "$HOME/.cache/nyu/mnist" \
  --run-dir .build/mnist-reference-reproduction

uv run --project science-dl/final-project \
  --env-file science-dl/final-project/.env \
  science-dl/final-project/mnist_reference.py evaluate \
  --data-dir "$HOME/.cache/nyu/mnist" \
  --run-dir science-dl/final-project/results/mnist-reference
```

Every CLI training/evaluation execution logs online to project
`mnist-gate-recovery`, group `mnist-reference`, with its corresponding job type.
`--wandb-project` and `--wandb-name` override the defaults. Authentication/sync
failures remain visible. Training charts use epochs 0–5; best-checkpoint metrics
are separate from final-epoch metrics. Evaluation creates a separate run without
retraining. No CSV logs, SVG plots, local metric reports, or duplicate run bundles
are generated. The SDK's own temporary logs/cache remain under ignored
`.build/wandb/`; these are required for its upload process.

## Minimal local checkpoint and ticket 005 interface

Only three files remain in [`results/mnist-reference/`](results/mnist-reference/):
`reference.pt` (plain CPU `state_dict`), `config.json` (versioned loading and
preprocessing settings), and `split_indices.pt` (int64 `train`/`validation`
indices into original training-file order). These are inputs to ticket 005,
retained locally so a normal clone can reload the reference without a W&B
artifact download. Model/data artifact uploads are not implemented. Source
capture is disabled and environment dictionaries are never logged.

With the project directory on the Python import path (or as working directory):

```python
from pathlib import Path
from mnist_reference import (
    configure_runtime, layer_io, load_reference, make_loader, training_data,
)

model, config, splits = load_reference(Path("results/mnist-reference"))
configure_runtime(config)
dataset = training_data(Path.home() / ".cache/nyu/mnist", config["normalization"])
images, labels = next(iter(make_loader(dataset, splits["train"], config)))
inputs, outputs = layer_io(model, images)
# inputs [batch,784]; outputs [batch,128], before ReLU.
```

`load_reference` uses `weights_only=True`, performs no network/data access, and
returns a frozen CPU/eval model. `fc1` has weight `[128,784]` and bias `[128]`;
normal forward hooks and replacement by ticket 002's module work. `layer_io` is
a no-gradient reference helper. Gate optimization should call the modified
model directly. `evaluate` is reusable without logging for programmatic checks;
the CLI publishes its results to W&B.

The data reader downloads only the two training gzip files from the OSSCI
mirror, validates known checksums and IDX payloads, and keeps the cache outside
Git. It has no official-test-file path. No NumPy or torchvision is required.

## Verification

The original and first online repeat produced identical checkpoint tensors,
splits, and all epoch metrics. Fresh reload reproduced validation metrics
exactly, and repeated inference was bitwise equal. The online repeat took
7.053 seconds for training plus epoch evaluation/logging calls on an Intel
Xeon Gold 6134 CPU (one intra-op thread); SDK initialization/final sync are
outside that timer. PyTorch was 2.14.1+cpu under Python 3.13.1, W&B 0.31.0.

The simplified evaluation command was also verified online:
[checkpoint reload](https://forge.coreweave.com/wandb/sunildkumar-nyu/mnist-gate-recovery/runs/ixuxbbo6)
reproduced 97.10% accuracy and 0.0987157 loss without writing a local metric report.

Dataset-free tests cover split coverage/disjointness, frozen checkpoint loading,
layer hooks/replacement, credential exclusion from logged config, and the
W&B-only metric path with exactly three checkpoint files. Run:

```sh
uv run --project science-dl/final-project pytest science-dl/final-project/tests
uv run --project science-dl/final-project ruff check science-dl/final-project/mnist_reference.py science-dl/final-project/tests/test_mnist_reference.py
uv run --project science-dl/final-project ruff format --check science-dl/final-project/mnist_reference.py science-dl/final-project/tests/test_mnist_reference.py
```

PyTorch emits an optional NumPy warning; this code does not use NumPy. An existing
project-wide import-order lint issue in `analysis/gate-scaling/plot_gate_scaling.py`
is unrelated. This classifier is a trained reference, not a globally optimal
solution or evidence that learned gates outperform LASER. Ticket 005 must fix
its protocol before using the official test set.
