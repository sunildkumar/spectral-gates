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
3.13.1 on Linux. No competing package layout or dependency versions were added.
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
There was one completed five-epoch experiment, with no tuning or budget extension.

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
