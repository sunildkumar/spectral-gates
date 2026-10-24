# MNIST trained reference (ticket 004)

The five-epoch CPU run met the agreed adequacy criterion. The best validation
checkpoint is **epoch 4: 97.10% accuracy, cross-entropy 0.0987157** on 10,000
validation examples. The untrained model scored 11.23%. Epoch 5 scored 97.05%;
`reference.pt` contains epoch 4, selected by highest validation accuracy (earliest
epoch wins ties). These are validation results used for checkpoint selection,
not an unbiased final test estimate. The official test files were neither
downloaded nor evaluated.

## Agreed experiment

The owner approved this contract after reviewing ticket 004 and its dependencies:

- `Flatten → fc1: Linear(784,128) → ReLU → fc2: Linear(128,10)`, both with biases,
  no dropout. `fc1` is the replacement target for ticket 005.
- Float32 inputs: `(pixel / 255.0 - 0.1307) / 0.3081`; no augmentation.
- Seeded random 50,000/10,000 partition of the 60,000 official training examples.
  Split seed 20261023, model seed 42, shuffle seed 43. Exact indices are saved.
- Adam at 0.001 with PyTorch defaults (betas 0.9/0.999, epsilon 1e-8,
  weight decay 0, AMSGrad off), batch size 128, five epochs, no scheduler.
  The final training batch has 80 examples; it is retained.
- Best validation checkpoint; adequacy requires at least 95% validation accuracy.
  A miss requires discussion before extending the budget. This run passed.
- CPU, one intra-op thread, deterministic algorithms, zero loader workers.
  Repeatability is scoped to these recorded software/hardware settings, rather
  than promised across PyTorch versions or platforms.

## Reproduce or reload

Run from the repository root. Use a dataset cache outside Git, such as
`$HOME/.cache/nyu/mnist`; `/tmp/nyu-ticket004-mnist` was used for this run.
The reader retrieves only the two training IDX gzip files from the OSSCI mirror,
checks their known MD5 checksums and IDX headers/payload lengths, and normalizes
images with the fixed constants. Checksums and source URLs are in `metrics.json`.
No torchvision or NumPy dependency is needed.

```sh
uv sync --project science-dl/final-project --locked

# Train into a NEW directory; an existing directory is deliberately rejected.
uv run --project science-dl/final-project science-dl/final-project/mnist_reference.py train \
  --data-dir "$HOME/.cache/nyu/mnist" \
  --run-dir .build/mnist-reference-reproduction

# Reload the committed best checkpoint and evaluate ONLY its saved validation split.
uv run --project science-dl/final-project science-dl/final-project/mnist_reference.py evaluate \
  --data-dir "$HOME/.cache/nyu/mnist" \
  --run-dir science-dl/final-project/results/mnist-reference

uv run --project science-dl/final-project pytest science-dl/final-project/tests
uv run --project science-dl/final-project ruff check science-dl/final-project/mnist_reference.py science-dl/final-project/tests/test_mnist_reference.py
uv run --project science-dl/final-project ruff format --check science-dl/final-project/mnist_reference.py science-dl/final-project/tests/test_mnist_reference.py
```

This execution used a dedicated uv environment at `/tmp/nyu-ticket004-env` with
`UV_PROJECT_ENVIRONMENT` and a `/tmp` uv cache to avoid slow shared-filesystem
installation. Both dependency files are copied byte-for-byte from ticket 002's
`codex/spectral-gating-modules` branch (PR #51): PyTorch 2.14.1+cpu under Python
3.13.1 on Linux. No competing package layout or PyTorch versions were added. The later optional
W&B integration extends this lockfile with the `tracking` extra.
The new `mnist_reference.py` sits alongside ticket 002's `spectral_gating.py`.
PyTorch warns that optional NumPy is absent; this code does not use its NumPy API.

## Saved artifacts and ticket 005 interface

[`results/mnist-reference/`](results/mnist-reference/) contains:

| File | Meaning |
| --- | --- |
| `reference.pt` | Plain CPU PyTorch `state_dict`, best epoch; keys `fc1.weight`, `fc1.bias`, `fc2.weight`, `fc2.bias`. |
| `config.json` | Version 1 architecture, preprocessing, seeds, split sizes, training and deterministic runtime settings. |
| `split_indices.pt` | Dictionary of int64 `train` and `validation` index tensors into original training-file order. |
| `learning_curves.csv` | Sample-weighted cross-entropy and accuracy, evaluated after each epoch on the full train/validation partitions, including epoch 0. |
| `learning_curves.svg` | Loss and accuracy curves from the CSV. |
| `metrics.json` | Selected epoch/metrics, adequacy, repeat inference check, runtime, software build and data provenance. |
| `reload_evaluation.json` | Validation metrics from a separate process loading the saved checkpoint without training. |

With `science-dl/final-project` on the Python import path (or as the working
directory), ticket 005 can use:

```python
from pathlib import Path
from mnist_reference import (
    configure_runtime, layer_io, load_reference, make_loader, training_data,
)

model, config, splits = load_reference(Path("results/mnist-reference"))
configure_runtime(config)
dataset = training_data(Path.home() / ".cache/nyu/mnist", config["normalization"])
loader = make_loader(dataset, splits["train"], config)
images, labels = next(iter(loader))
inputs, reference_outputs = layer_io(model, images)
# inputs: [batch, 784]; reference_outputs: [batch, 128], before ReLU.
# model.fc1 is a standard nn.Linear with weight [128,784] and bias [128].
# Replace it using ticket 002's module; preserve the bias.
```

`load_reference` performs no data access, loads with `weights_only=True` on CPU,
and returns an eval-mode model with every parameter frozen. Ordinary forward
hooks on `fc1` also work. `layer_io` is a no-gradient reference-output helper;
gradient-bearing gate optimization should call the modified model directly.
`evaluate` is reusable for loss/accuracy and uses inference mode. No gates,
recovery optimization, SVD, or ticket 003 checks are implemented here.

## Validation and execution record

Hardware: Intel Xeon Gold 6134 @ 3.20 GHz, x86_64 Linux; one PyTorch intra-op
thread. Training plus all epoch train/validation evaluations took 7.813 seconds;
data parsing, training, best-checkpoint reload, and verification together took
8.741 seconds with already-downloaded files. Network transfer and environment
setup are excluded. An initial attempt stopped at a sandbox DNS restriction
before any training; the two files were then downloaded separately and checked.
That original run completed five epochs with no tuning or budget extension.
The separately recorded W&B repeat below uses the same contract.

A separate process reloaded epoch 4 and reproduced loss and accuracy exactly.
The frozen checkpoint produced bitwise-equal logits on repeated evaluation of
128 validation images. Dataset-free tests verify partition coverage/disjointness,
checkpoint round trips, frozen parameters, layer I/O against a forward hook,
and replacing `fc1` without changing predictions. The learning-curve figure was
visually inspected. Ruff lint and formatting checks passed for the new module
and its tests. A broader project lint attempt found an existing import-order
issue in `analysis/gate-scaling/plot_gate_scaling.py`; that unrelated file was
left unchanged.

This reference validates a small learned classifier and supplies inputs for
controlled recovery. It makes no claim of global optimality, superiority to
LASER, or downstream gate recovery success. Ticket 005 must establish its
protocol before using the official test set.

![MNIST training and validation curves](results/mnist-reference/learning_curves.svg)

## Optional W&B logging

The experiment selects W&B project **`mnist-gate-recovery`**, group
`mnist-reference`, and job type `train-reference`. Override the project/name
with `--wandb-project` / `--wandb-name`. W&B is an optional `tracking` extra;
ordinary training and checkpoint loading do not import or require it.

Copy `.env.example` to `.env` and enter `WANDB_API_KEY` and `WANDB_ENTITY`
locally. Set `WANDB_BASE_URL=https://api.forge.coreweave.com` for this
academic account (the template includes it). Both `.env` and `.env.*` are already ignored by the root Git rules;
`.env.example` contains only blank placeholders. No project variable is required.
`uv --env-file` explicitly loads credentials, so no dotenv Python dependency or
automatic search through parent directories is needed. In an isolated worktree,
pass the path to the main checkout's existing `.env`; do not copy its contents
into source, commands, or chat.

```sh
# From the repository root, use an absolute path for an external credential file.
# This example assumes a local project .env; replace that path in a worktree.
uv run --project science-dl/final-project --extra tracking \
  --env-file science-dl/final-project/.env \
  science-dl/final-project/mnist_reference.py train \
  --data-dir "$HOME/.cache/nyu/mnist" \
  --run-dir .build/mnist-reference-wandb-reproduction --wandb
```

Logging requires the key and entity explicitly, uses the endpoint selected by
`WANDB_BASE_URL`, and runs in online mode. Authentication/sync errors fail
visibly. The verified academic team is `sunildkumar-nyu`; the organization
`sunildkumar-nyu-org` cannot receive runs directly. Earlier attempts with the
username or organization stopped before training. Local SDK logs live under
the ignored `.build/wandb/` directory.

W&B receives the fixed experiment configuration, epoch 0–5 train/validation
loss and accuracy, sample counts, and best-checkpoint/runtime/determinism
summaries. Charts use `epoch` as their x-axis. The final-epoch metrics and
selected-best metrics are separate, so epoch 5 cannot overwrite epoch 4's best
score. W&B also records normal run metadata and console logs. Source-code
capture is disabled, and no environment dictionary is logged.

Checkpoint, split-index, dataset, and result-file uploads are not implemented.
An initial request including checkpoint artifacts was rejected by automatic
approval review; the implementation was reduced to metrics/configuration logging.
`tracking.json` beside the local results records the run ID, URL, project, group,
and installed SDK version without credentials.


### Completed online repeat

[Run `1u8s0inr`](https://forge.coreweave.com/wandb/sunildkumar-nyu/mnist-gate-recovery/runs/1u8s0inr)
finished successfully with W&B SDK 0.31.0. The SDK reported syncing history steps
0–5, summaries, and console logs, with zero artifact/media uploads. The owner confirmed
that the run and logged results look correct in the dashboard.

Local records are in [`results/mnist-reference-wandb/`](results/mnist-reference-wandb/).
This second completed five-epoch run reproduced every checkpoint tensor, split
index, and epoch metric from the original run exactly. Best validation accuracy
is again 97.10%, loss 0.0987157, at epoch 4; epoch 5 is 97.05%. Training plus
epoch evaluation/logging calls took 7.053 seconds; data parsing through checkpoint
verification took 7.971 seconds. SDK initialization/final sync are outside those
timers. A fresh reload matched the recorded validation metrics, and repeat
inference was bitwise equal. The official test set remained untouched.

Three dataset-free tests and scoped Ruff lint/format checks pass, including a
mock-SDK check that fixed configuration and the requested project are logged
without the API key. No credentials are present in committed files. The original
result bundle remains the canonical ticket 005 reference; the repeat confirms
logging without replacing it.
