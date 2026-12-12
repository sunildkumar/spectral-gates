"""Compare frozen supervised implementations on the actual pinned 0.6B model.

Each sample imports a sealed source snapshot and uses its existing GateTrainer,
factor codec and PEFT integration on fixed answer-only text fixtures. Three
updates, a checkpoint between validation events, relocation and resumed training
exercise initialization, masking, gradients, selection and optimizer replay.
The comparison retains raw exact-equality and tolerance flags. These diagnostic
fixtures are not task-learning runs or evidence of full-training equivalence.
"""

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
from pathlib import Path

import torch

ROWS = [
    {
        "example_id": "regression-qa-short",
        "question": "The capital of France is",
        "answer": " Paris.",
    },
    {
        "example_id": "regression-qa-long",
        "question": "Name two primary colors:",
        "answer": " red and blue.",
    },
    {
        "example_id": "regression-label",
        "question": "Classify this statement as true or false: Water is wet.\nLabel:",
        "answer": " true",
    },
    {
        "example_id": "regression-context",
        "question": "Context: Ada studies mathematics. Ben studies history.\nQuestion: What does Ada study?\nAnswer:",
        "answer": " mathematics",
    },
    {"example_id": "regression-partial", "question": "One plus one equals", "answer": " two."},
]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def seal(source):
    manifest = json.loads((source / "source-manifest.json").read_text())
    for name, expected in manifest["files"].items():
        if digest(source / name) != expected:
            raise ValueError("Executed source snapshot hash mismatch")
    return {
        "path": str(source / "source-manifest.json"),
        "sha256": digest(source / "source-manifest.json"),
        "head": manifest["head"],
    }


def sample(args):
    source = args.source.resolve()
    source_identity = seal(source)
    sys.path.insert(0, str(source))
    from transformers import TrainerCallback, set_seed

    import qwen_gates as qg
    from gate_data import AnswerOnlyCollator, answer_loss
    from gate_training import GateTrainer, RunConfig
    from lora_adapters import LoRACheckpoints, backbone_digest, install_lora
    from qwen_recovery import frozen_digest
    from referenced_factors import ReferencedFactors
    from supervised_campaign import install_factors
    from supervised_training import ExposurePolicy

    class SavedInterruption(RuntimeError):
        pass

    class Capture(TrainerCallback):
        def __init__(self, stop=None):
            self.stop, self.gradients = stop, []

        def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
            self.gradients.append(
                torch.cat(
                    [p.grad.detach().cpu().flatten() for p in model.parameters() if p.requires_grad]
                )
            )

        def on_save(self, args, state, control, **kwargs):
            if state.global_step == self.stop:
                raise SavedInterruption("Simulated interruption after a complete checkpoint")

    args.output.mkdir(parents=True, exist_ok=False)
    set_seed(11)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    spec = None
    if getattr(args, "model_spec", None) is not None:
        from model_spec import load_spec

        spec = load_spec(args.model_spec)
    model, tokenizer = qg.load_pretrained(**({} if spec is None else {"spec": spec}))
    model.to(args.device).eval().requires_grad_(False)
    frozen = backbone_digest(model)
    collator = AnswerOnlyCollator(tokenizer)
    batch = collator(ROWS)
    inputs = {k: v.to(args.device) for k, v in collator.model_inputs(batch).items()}
    live = {k: v.to(args.device) if torch.is_tensor(v) else v for k, v in batch.items()}
    result = {
        "source": source_identity,
        "fixture_rows": ROWS,
        "family": args.family,
        "device": args.device,
        "runtime": {n: str(__import__(n).__version__) for n in ("torch", "transformers", "peft")},
        "model_manifest": None
        if spec is None
        else {
            "path": str(args.model_spec),
            "sha256": digest(args.model_spec),
            "identity_sha256": spec["identity_sha256"],
        },
        "batch": {k: v.cpu() if torch.is_tensor(v) else v for k, v in batch.items()},
    }

    def install():
        set_seed(11)
        if args.family == "lora":
            return (
                install_lora(model, **({} if spec is None else {"spec": spec})),
                LoRACheckpoints(**({} if spec is None else {"spec": spec})),
            )
        handle, report = install_factors(
            model, args.factors, args.family, **({} if spec is None else {"spec": spec})
        )
        return handle, ReferencedFactors([(p, r["path"]) for p, r in report["sources"].items()])

    def observe():
        with torch.inference_mode():
            logits = model(**inputs, use_cache=False).logits
            loss = answer_loss(logits, live)
            # Compare full vocabulary at three valid positions per fixture.
            positions = batch["attention_mask"].sum(1).sub(1)
            selected = torch.stack(
                [logits[i, max(0, int(p) - 2) : int(p) + 1].cpu() for i, p in enumerate(positions)]
            )
            return {
                "logits": selected,
                "loss": loss["per_example_sum"].cpu(),
                "answer_lengths": batch["answer_lengths"],
            }

    def validation(model, step):
        value = observe()
        return {
            "primary_score": {0: 0.4, 1: 0.5, 2: 0.5, 3: 0.49}[step],
            "selection_ce": float(value["loss"].sum()) / sum(value["answer_lengths"]),
        }

    def vector(handle):
        return torch.cat([p.detach().cpu().flatten() for _, p in handle.gate_parameters()])

    def rng():
        numpy_state = __import__("numpy").random.get_state()
        return {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if args.device == "cuda:0" else [],
            "python": random.getstate(),
            "numpy": [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]],
        }

    config = RunConfig(
        11,
        13,
        17,
        0.0003 if args.family == "lora" else 0.3,
        "cosine",
        1,
        3,
        3,
        save_steps=1,
        validation_steps=2,
    )

    def trainer(output, capture):
        handle, codec = install()
        return GateTrainer(
            handle=handle,
            run_config=config,
            output_dir=output,
            train_dataset=ROWS,
            data_collator=collator,
            cpu=args.device == "cpu",
            validation_hook=validation,
            selection_metric="primary_score",
            selection_loss_metric="selection_ce",
            selection_policy=ExposurePolicy(patience_epochs=10),
            callbacks=[capture],
            checkpoint_io=codec,
        )

    result["base"] = observe()
    capture = Capture()
    full = trainer(args.output / "full", capture)
    frozen_state = backbone_digest if args.family == "lora" else frozen_digest
    installed_frozen = frozen_state(model)
    result["initial"] = observe()
    result["initial_vector"] = vector(full.handle)
    result["count"] = result["initial_vector"].numel()
    full.train()
    result["final"] = observe()
    result["final_vector"] = vector(full.handle)
    result["gradients"] = capture.gradients
    result["selection"] = full.selection
    result["patience"] = full.score_progress.state
    result["position"] = full.data_position()
    result["counts"] = [full.committed_examples, full.input_tokens, full.answer_tokens]
    result["trace"] = full.data_trace
    result["optimizer"] = full.optimizer.state_dict()
    result["scheduler"] = full.lr_scheduler.state_dict()
    result["rng"] = rng()
    result["validation_history"] = [
        {k: v for k, v in row.items() if k.startswith("validation/")}
        for row in map(json.loads, full.metrics_history().splitlines())
        if any(k.startswith("validation/") for k in row)
    ]
    result["frozen_full"] = frozen_state(model) == installed_frozen
    codec = full.checkpoint_io
    full.handle.restore()
    selected = torch.load(args.output / "full/best/gates.pt", map_location="cpu", weights_only=True)
    loaded = codec.load(model, selected)
    result["selected_reload"] = observe()
    loaded.restore()
    interrupted = trainer(args.output / "interrupted", Capture(stop=1))
    try:
        interrupted.train()
    except SavedInterruption:
        pass
    else:
        raise RuntimeError("Regression failed to interrupt between validation events")
    relocated = args.output / "relocated-checkpoint"
    shutil.copytree(args.output / "interrupted/checkpoint-1", relocated)
    interrupted_trace = interrupted.data_trace
    interrupted.handle.restore()
    shutil.rmtree(args.output / "interrupted")
    resumed_capture = Capture()
    resumed = trainer(args.output / "resumed", resumed_capture)
    resumed.train(resume_from_checkpoint=str(relocated))
    result["resumed"] = {
        "vector": vector(resumed.handle),
        "output": observe(),
        "selection": resumed.selection,
        "patience": resumed.score_progress.state,
        "position": resumed.data_position(),
        "counts": [
            resumed.committed_examples,
            resumed.prior_input_tokens + resumed.input_tokens,
            resumed.prior_answer_tokens + resumed.answer_tokens,
        ],
        "trace": interrupted_trace + resumed.data_trace,
        "optimizer": resumed.optimizer.state_dict(),
        "scheduler": resumed.lr_scheduler.state_dict(),
        "gradients": resumed_capture.gradients,
        "rng": rng(),
        "validation_history": [
            {k: v for k, v in row.items() if k.startswith("validation/")}
            for row in map(json.loads, resumed.metrics_history().splitlines())
            if any(k.startswith("validation/") for k in row)
        ],
    }
    result["frozen_resumed"] = frozen_state(model) == installed_frozen
    resumed.handle.restore()
    result["frozen_source"] = backbone_digest(model) == frozen
    torch.save(result, args.output / "measurements.pt")
    print(
        json.dumps(
            {
                "measurements": str(args.output / "measurements.pt"),
                "sha256": digest(args.output / "measurements.pt"),
            }
        )
    )


def compare(args):
    old, new = [torch.load(p, map_location="cpu", weights_only=True) for p in (args.old, args.new)]
    flags = []

    def check(a, b, path, atol=1e-6, rtol=1e-4):
        if torch.is_tensor(a):
            flags.append(
                {
                    "path": path,
                    "exact": torch.equal(a, b),
                    "close": a.shape == b.shape
                    and a.dtype == b.dtype
                    and bool(torch.allclose(a, b, atol=atol, rtol=rtol)),
                    "max_absolute": float((a - b).abs().max()) if a.numel() else 0,
                    "atol": atol,
                    "rtol": rtol,
                }
            )
        elif isinstance(a, dict):
            if a.keys() != b.keys():
                raise ValueError(f"Measurement key mismatch: {path}")
            for key in a:
                check(a[key], b[key], path + "/" + str(key), atol, rtol)
        elif isinstance(a, (list, tuple)):
            if len(a) != len(b):
                raise ValueError(f"Measurement length mismatch: {path}")
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                check(x, y, path + "/" + str(i), atol, rtol)
        else:
            flags.append({"path": path, "exact": a == b, "close": a == b})

    for key in old:
        if key not in ("source", "runtime", "model_manifest"):
            # Initial states and discrete batch identities retain exact checks.
            exact = key in (
                "batch",
                "initial_vector",
                "selection",
                "patience",
                "position",
                "counts",
                "trace",
            )
            relative = key in ("base", "initial", "final", "selected_reload", "gradients")
            check(old[key], new[key], key, 0 if exact else 1e-6, 1e-4 if relative else 0)
    for label, run in (("old", old), ("new", new)):
        for key, resumed_key in (
            ("final_vector", "vector"),
            ("final", "output"),
            ("optimizer", "optimizer"),
            ("scheduler", "scheduler"),
            ("selection", "selection"),
            ("patience", "patience"),
            ("position", "position"),
            ("counts", "counts"),
            ("trace", "trace"),
            ("rng", "rng"),
            ("validation_history", "validation_history"),
        ):
            check(run[key], run["resumed"][resumed_key], label + "/resume/" + key, 1e-6, 0)
        check(
            run["gradients"][1:], run["resumed"]["gradients"], label + "/resume/gradients", 1e-6, 0
        )
        flags.extend(
            [
                {
                    "path": label + "/finite-gradients",
                    "close": len(run["gradients"]) == 3
                    and len(run["resumed"]["gradients"]) == 2
                    and all(
                        g.numel() == run["count"] and bool(g.isfinite().all())
                        for g in run["gradients"]
                    ),
                },
                {
                    "path": label + "/actual-update",
                    "close": not torch.equal(run["initial_vector"], run["final_vector"]),
                },
                {
                    "path": label + "/frozen",
                    "close": run["frozen_full"] and run["frozen_resumed"] and run["frozen_source"],
                },
                {
                    "path": label + "/selected-reload-ce",
                    "close": abs(
                        float(run["selected_reload"]["loss"].sum())
                        / sum(run["selected_reload"]["answer_lengths"])
                        - run["selection"]["selection_ce"]
                    )
                    <= 1e-6,
                },
            ]
        )
    report = {
        "old": {"path": str(args.old), "sha256": digest(args.old)},
        "new": {"path": str(args.new), "sha256": digest(args.new)},
        "checks": flags,
        "passed": all(f["close"] for f in flags),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"passed": report["passed"], "output": str(args.output)}))
    if not report["passed"]:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("sample")
    run.add_argument("--source", type=Path, required=True)
    run.add_argument("--factors", type=Path, required=True)
    run.add_argument("--family", choices=("independent", "cutoff", "lora"), required=True)
    run.add_argument(
        "--model-spec",
        type=Path,
        help="New-source side must exercise this prepared manifest loader",
    )
    run.add_argument("--device", choices=("cpu", "cuda:0"), required=True)
    run.add_argument("--output", type=Path, required=True)
    diff = commands.add_parser("compare")
    for name in ("old", "new", "output"):
        diff.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.command == "sample":
        if args.device == "cpu" and os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            raise ValueError("CPU qualification must hide CUDA devices")
        sample(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
