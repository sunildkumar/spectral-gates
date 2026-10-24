"""Ticket 004: CPU MNIST reference, with no official-test-set access."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import platform
import random
import struct
import time
import urllib.request
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset

# Original MNIST training files, hosted by the OSSCI mirror used by PyTorch.
FILES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
}
BASE_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"
CONFIG = {
    "format_version": 1,
    "architecture": {"input_dim": 784, "hidden_dim": 128, "classes": 10},
    "target_layer": "fc1",
    "normalization": {"mean": 0.1307, "std": 0.3081, "pixel_divisor": 255.0},
    "train_size": 50_000,
    "validation_size": 10_000,
    "split_seed": 20261023,
    "model_seed": 42,
    "shuffle_seed": 43,
    "epochs": 5,
    "batch_size": 128,
    "optimizer": "Adam",
    "learning_rate": 0.001,
    "adequacy_accuracy": 0.95,
    "selection": "highest validation accuracy; earliest epoch wins ties",
    "device": "cpu",
    "dtype": "float32",
    "threads": 1,
    "deterministic_algorithms": True,
    "num_workers": 0,
}


class ReferenceMLP(nn.Module):
    """fc1 is the rectangular replacement target; both layers retain biases."""

    def __init__(self, input_dim: int = 784, hidden_dim: int = 128, classes: int = 10):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, classes)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.relu(self.fc1(self.flatten(inputs))))


def configure_runtime(config: dict) -> None:
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(config["deterministic_algorithms"])
    random.seed(config["model_seed"])
    torch.manual_seed(config["model_seed"])


def training_data(data_dir: Path, normalization: dict) -> TensorDataset:
    """Download/check only the two official training files; validate IDX headers."""
    data_dir.mkdir(parents=True, exist_ok=True)
    contents = {}
    for name, expected in FILES.items():
        path = data_dir / name
        if not path.exists():
            with urllib.request.urlopen(BASE_URL + name, timeout=60) as response:
                compressed = response.read()
            if hashlib.md5(compressed).hexdigest() != expected:
                raise ValueError(f"Checksum mismatch for downloaded {name}")
            path.write_bytes(compressed)
        compressed = path.read_bytes()
        if hashlib.md5(compressed).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for cached {path}")
        contents[name] = gzip.decompress(compressed)
    images = contents["train-images-idx3-ubyte.gz"]
    labels = contents["train-labels-idx1-ubyte.gz"]
    if struct.unpack(">IIII", images[:16]) != (2051, 60000, 28, 28):
        raise ValueError("Unexpected MNIST training image header")
    if struct.unpack(">II", labels[:8]) != (2049, 60000):
        raise ValueError("Unexpected MNIST training label header")
    if len(images) != 16 + 60000 * 784 or len(labels) != 8 + 60000:
        raise ValueError("Unexpected MNIST payload length")
    x = torch.frombuffer(bytearray(images[16:]), dtype=torch.uint8).reshape(-1, 1, 28, 28)
    x = x.to(torch.float32).div_(normalization["pixel_divisor"])
    x.sub_(normalization["mean"]).div_(normalization["std"])
    y = torch.frombuffer(bytearray(labels[8:]), dtype=torch.uint8).to(torch.int64)
    if not bool(((y >= 0) & (y < 10)).all()):
        raise ValueError("Invalid MNIST labels")
    return TensorDataset(x, y)


def split_indices(config: dict) -> dict:
    generator = torch.Generator().manual_seed(config["split_seed"])
    order = torch.randperm(config["train_size"] + config["validation_size"], generator=generator)
    return {"train": order[: config["train_size"]], "validation": order[config["train_size"] :]}


def make_loader(dataset, indices: torch.Tensor, config: dict, *, shuffle: bool = False):
    return DataLoader(
        Subset(dataset, indices.tolist()),
        batch_size=config["batch_size"],
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(config["shuffle_seed"]),
        num_workers=config["num_workers"],
    )


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader) -> dict:
    model.eval()
    loss_sum, correct, count = 0.0, 0, 0
    for x, y in loader:
        logits = model(x)
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(dim=1) == y).sum().item()
        count += len(y)
    return {"loss": loss_sum / count, "accuracy": correct / count, "examples": count}


def load_reference(run_dir: Path | str) -> tuple[ReferenceMLP, dict, dict]:
    """Return frozen CPU/eval model, config, and split indices without any dataset access."""
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    if config["format_version"] != 1:
        raise ValueError("Unsupported reference format")
    model = ReferenceMLP(**config["architecture"])
    model.load_state_dict(
        torch.load(run_dir / "reference.pt", map_location="cpu", weights_only=True)
    )
    model.eval().requires_grad_(False)
    splits = torch.load(run_dir / "split_indices.pt", map_location="cpu", weights_only=True)
    return model, config, splits


def layer_io(model: ReferenceMLP, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Obtain fc1's normalized flattened input and pre-ReLU output for ticket 005."""
    with torch.no_grad():
        flat = model.flatten(inputs)
        return flat, model.fc1(flat)


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_curves(path: Path, history: list[dict]) -> None:
    """Dependency-free SVG with separate panels for loss and accuracy."""
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="340" viewBox="0 0 900 340">',
        '<rect width="900" height="340" fill="white"/>',
        '<g font-family="sans-serif" font-size="13">',
    ]
    for panel, metric in enumerate(("loss", "accuracy")):
        left = 65 + panel * 450
        values = [row[f"{split}_{metric}"] for row in history for split in ("train", "validation")]
        low, high = (0, max(values) * 1.1) if metric == "loss" else (0, 1)
        parts.append(f'<text x="{left}" y="25">{metric} (post-epoch evaluation)</text>')
        parts.append(f'<path d="M {left} 45 V 270 H {left + 355}" fill="none" stroke="black"/>')
        for tick in range(6):
            value = low + (high - low) * tick / 5
            y = 270 - tick * 225 / 5
            parts.append(f'<text x="{left - 8}" y="{y + 4}" text-anchor="end">{value:.2f}</text>')
        for epoch in range(len(history)):
            x = left + epoch * 355 / max(1, len(history) - 1)
            parts.append(f'<text x="{x}" y="290" text-anchor="middle">{epoch}</text>')
        parts.append(f'<text x="{left + 150}" y="312">Epoch</text>')
        for split, color in (("train", "#1664b4"), ("validation", "#c84e00")):
            points = " ".join(
                f"{left + i * 355 / max(1, len(history) - 1):.2f},"
                f"{270 - (row[f'{split}_{metric}'] - low) * 225 / (high - low):.2f}"
                for i, row in enumerate(history)
            )
            parts.append(
                f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>'
            )
            offset = 0 if split == "train" else 140
            parts.append(f'<text x="{left + offset}" y="332" fill="{color}">{split}</text>')
    parts.append("</g></svg>\n")
    path.write_text("\n".join(parts))


WANDB_PROJECT = "mnist-gate-recovery"


def start_tracking(project: str, name: str):
    """Authenticate via environment only; never upload environment or credential files."""
    import wandb

    if not os.environ.get("WANDB_API_KEY") or not os.environ.get("WANDB_ENTITY"):
        raise ValueError("W&B logging requires WANDB_API_KEY and WANDB_ENTITY in the environment")
    local_logs = Path(__file__).resolve().parents[2] / ".build" / "wandb"
    local_logs.mkdir(parents=True, exist_ok=True)
    run = wandb.init(
        project=project,
        entity=os.environ["WANDB_ENTITY"],
        name=name,
        group="mnist-reference",
        job_type="train-reference",
        config=CONFIG,
        mode="online",
        dir=str(local_logs),
        settings=wandb.Settings(disable_code=True),
    )
    run.define_metric("epoch")
    run.define_metric("train/*", step_metric="epoch")
    run.define_metric("validation/*", step_metric="epoch")
    return run


def train(data_dir: Path, run_dir: Path, run=None) -> None:
    # Refuse overwriting an existing run, including a partially completed one.
    run_dir.mkdir(parents=True, exist_ok=False)
    config = CONFIG.copy()
    configure_runtime(config)
    write_json(run_dir / "config.json", config)
    started = time.perf_counter()
    dataset = training_data(data_dir, config["normalization"])
    splits = split_indices(config)
    torch.save(splits, run_dir / "split_indices.pt")
    train_loader = make_loader(dataset, splits["train"], config, shuffle=True)
    train_eval = make_loader(dataset, splits["train"], config)
    val_loader = make_loader(dataset, splits["validation"], config)
    model = ReferenceMLP(**config["architecture"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    history, best_accuracy, best_epoch = [], -1.0, None
    training_started = time.perf_counter()
    for epoch in range(config["epochs"] + 1):
        if epoch:
            model.train()
            for x, y in train_loader:
                optimizer.zero_grad(set_to_none=True)
                F.cross_entropy(model(x), y).backward()
                optimizer.step()
        train_metrics, val_metrics = evaluate(model, train_eval), evaluate(model, val_loader)
        row = {
            "epoch": epoch,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"validation_{k}": v for k, v in val_metrics.items()},
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        if run is not None:
            run.log(
                {
                    "epoch": epoch,
                    **{
                        key.replace("_", "/", 1): value
                        for key, value in row.items()
                        if key != "epoch"
                    },
                }
            )
        if epoch and val_metrics["accuracy"] > best_accuracy:
            best_accuracy, best_epoch = val_metrics["accuracy"], epoch
            torch.save(model.state_dict(), run_dir / "reference.pt")
    training_seconds = time.perf_counter() - training_started
    with (run_dir / "learning_curves.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(history)
    write_curves(run_dir / "learning_curves.svg", history)
    frozen, _, _ = load_reference(run_dir)
    sample = dataset.tensors[0][splits["validation"][:128]]
    with torch.inference_mode():
        deterministic = torch.equal(frozen(sample), frozen(sample))
    result = {
        "best_epoch": best_epoch,
        "validation": evaluate(frozen, val_loader),
        "adequacy_met": best_accuracy >= config["adequacy_accuracy"],
        "repeated_inference_bitwise_equal": deterministic,
        "training_and_epoch_evaluation_seconds": training_seconds,
        "total_seconds_including_data_and_reload": time.perf_counter() - started,
        "software": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "platform": platform.platform(),
            "cpu": platform.processor(),
            "torch_build": torch.__config__.show(),
        },
        "dataset": {
            name: {"url": BASE_URL + name, "md5": checksum} for name, checksum in FILES.items()
        },
        "official_test_accessed": False,
    }
    write_json(run_dir / "metrics.json", result)
    print(json.dumps(result, indent=2), flush=True)
    if run is not None:
        write_json(
            run_dir / "tracking.json",
            {
                "project": run.project,
                "run_id": run.id,
                "url": run.url,
                "wandb_version": version("wandb"),
                "group": "mnist-reference",
            },
        )
        run.summary.update(
            {
                "best_epoch": best_epoch,
                "best_validation_accuracy": result["validation"]["accuracy"],
                "best_validation_loss": result["validation"]["loss"],
                "adequacy_met": result["adequacy_met"],
                "repeated_inference_bitwise_equal": deterministic,
                "training_and_epoch_evaluation_seconds": training_seconds,
                "total_seconds_including_data_and_reload": result[
                    "total_seconds_including_data_and_reload"
                ],
                "official_test_accessed": False,
            }
        )
    if not deterministic:
        raise RuntimeError("Repeated inference was not bitwise equal")
    if not result["adequacy_met"]:
        raise SystemExit("Adequacy threshold missed; report before extending the fixed budget.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "evaluate"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--wandb", action="store_true", help="Log an online W&B training run")
    parser.add_argument("--wandb-project", default=WANDB_PROJECT)
    parser.add_argument("--wandb-name", default="mnist-reference-seed42")
    args = parser.parse_args()
    if args.wandb and args.command != "train":
        parser.error("--wandb is supported only for training")
    if args.command == "train":
        if args.run_dir.exists():
            parser.error("Training requires a new --run-dir")
        context = (
            start_tracking(args.wandb_project, args.wandb_name) if args.wandb else nullcontext()
        )
        with context as run:
            train(args.data_dir, args.run_dir, run=run)
    else:
        model, config, splits = load_reference(args.run_dir)
        configure_runtime(config)
        dataset = training_data(args.data_dir, config["normalization"])
        print(
            json.dumps(
                evaluate(model, make_loader(dataset, splits["validation"], config)), indent=2
            )
        )


if __name__ == "__main__":
    main()
