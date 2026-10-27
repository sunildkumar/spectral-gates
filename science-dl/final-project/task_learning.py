"""Prepare a bounded CounterFact fitting comparison and measure its numerical floor.

The CLI writes a proposal for two separate single-matrix gate runs on the saved
24 diagnostic examples, without loading a tokenizer, model, or raw dataset.
The Python fidelity helper compares original, dense SVD, and all-open factorized
execution on supplied answer-only batches. It retains scalar errors and exact
input tokens rather than vocabulary logits. Training and generation evaluation
belong to gate_training and the shared evaluator respectively.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

MANIFEST_SHA256 = "07ea67ce53c56acd76101494c389b622a55bc0742b28a459e13f9e33cf5cdb65"
PROJECT = Path(__file__).resolve().parent
MANIFEST = PROJECT / "experiments/gates/data/counterfact-split-v1.json"
MODEL = "Qwen/Qwen3-0.6B-Base"
REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
TARGET_PATH = "model.layers.26.mlp.down_proj"


def build_proposal(manifest_path=MANIFEST):
    """Return the explicit run/data proposal bound to the saved diagnostic IDs."""
    from gate_training import RunConfig
    from qwen_gates import GateTarget

    raw = Path(manifest_path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != MANIFEST_SHA256:
        raise ValueError("Expected ticket 007's exact counterfact-split-v1 manifest")
    manifest = json.loads(raw)
    config = RunConfig(
        initialization_seed=11,
        training_seed=13,
        shuffle_seed=17,
        learning_rate=0.001,
        scheduler="constant",
        microbatch_size=1,
        accumulation_steps=4,
        max_steps=200,
        optimizer="adam",
        warmup_steps=0,
        max_grad_norm=0,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        save_steps=25,
        validation_steps=25,
        logging_steps=1,
    )
    # Qwen3-0.6B down_proj has reduced rank 1024. Resolve/assert against
    # the loaded matrix before constructing gates in a future execution command.
    rank = 1024
    independent = GateTarget(26, "down_proj", "independent", initial_gates=0.9)
    cutoff = GateTarget(26, "down_proj", "cutoff", initial_cutoff=0.9 * (rank + 1), temperature=32)
    return {
        "schema_version": 1,
        "status": "proposal_only",
        "model": {"name": MODEL, "revision": REVISION, "tokenizer_revision": REVISION},
        "data": {
            "manifest_sha256": digest,
            "dataset_sha256": manifest["dataset"]["sha256"],
            "partition": "diagnostics",
            "example_ids": manifest["diagnostics_example_ids"],
            "split_seed": manifest["split_settings"]["split_seed"],
            "max_length": 2048,
            "truncation": False,
        },
        "target": {"module_path": TARGET_PATH, "expected_reduced_rank": rank},
        "reference": {
            "candidate_id": "layer26-down_proj-rho0.6",
            "retained_fraction": 0.6,
            "selection_access": "whole historical calibration partition",
        },
        "objective": "answer_cross_entropy",
        "singular_value_scale": 1,
        "regularization": 0,
        "runs": [
            {
                "formulation": "independent",
                "targets": [asdict(independent)],
                "initialization_status": "provisional",
                "run": asdict(config),
            },
            {
                "formulation": "cutoff",
                "targets": [asdict(cutoff)],
                "initialization_status": "provisional",
                "initialization_constraint": "interior cutoff off the known LASER 0.6 fraction",
                "run": asdict(replace(config, learning_rate=0.01)),
            },
        ],
        "evaluation_steps": list(range(0, config.max_steps + 1, 25)),
        "evaluation_partition": "diagnostics",
        "checkpoint_report": "initial_and_final; periodic fitting diagnostics",
        "comparison_report": {
            "states": ["base", "laser", "initial", "final"],
            "loss_reductions": ["initial_minus_final", "base_minus_final", "laser_minus_final"],
            "accuracy_gains": ["final_minus_initial", "final_minus_base", "final_minus_laser"],
            "initial_base_comparison": [
                "base_loss_minus_initial_loss",
                "initial_acc_minus_base_acc",
            ],
            "initial_advantage_is_learning": False,
        },
        "runtime": {
            "dtype": "float32",
            "tf32": False,
            "attention": "eager",
            "gradient_checkpointing": False,
            "use_cache": False,
            "deterministic_algorithms": True,
        },
        "budget": {
            "optimizer_steps_total": 400,
            "training_example_presentations_per_run": 800,
            "gate_evaluation_calls": 18,
            "reference_evaluation_calls": 2,
            "evaluated_example_presentations": 480,
            "proposed_wall_seconds_including_preflight": 3600,
            "automatic_retries": 0,
            "learning_rate_trials_per_formulation": 1,
        },
        "execution_blockers": [
            "009 integration review and diagnostic-partition hook wiring",
            "010 reviewed successful recovery for both formulations",
            "orchestrator approval of settings and explicit GPU-0 handoff",
            "layer-26 fidelity on these exact tokens under the recorded runtime",
        ],
    }


def measure_fidelity(handle, batches):
    """Compare source, dense reconstruction and open factors on answer-only batches.

    Uses the integration module's fixed tolerances on weights, valid projection
    outputs and valid logits. Padding errors remain visible separately. Reports
    answer CE for each path to expose loss differences due to reconstruction.
    Restores installed modules, gate values and individual module training modes
    even if comparison fails. Callers own runtime setup and exact-ID enforcement.
    """
    from contextlib import ExitStack
    from copy import deepcopy

    import torch

    import qwen_gates as qg
    from gate_data import answer_loss

    model = handle.model
    modules = handle.gated_modules()
    modes = [(module, module.training) for module in model.modules()]
    modes += [(module, module.training) for module in handle.originals.values()]
    cases = []
    dense = {}
    weights = {}
    with torch.no_grad():
        for path, module in modules.items():
            weight = (module.U * module.s) @ module.Vh
            original = handle.originals[path]
            error = float(
                (weight - original.weight).norm() / original.weight.norm().clamp_min(1e-30)
            )
            weights[path] = {
                "relative_error": error,
                "passed": bool(torch.isfinite(weight).all())
                and error <= qg.DIAGNOSTIC_TOLERANCES["weight_relative"],
            }
            dense[path] = deepcopy(original)
            dense[path].weight.copy_(weight)
            if module.bias is not None:
                dense[path].bias.copy_(module.bias)
            dense[path].requires_grad_(False)

        def forward(replacements, batch):
            for path, replacement in replacements.items():
                qg._replace_module(model, path, replacement)
            try:
                return qg._run_model(model, batch["input_ids"], batch["attention_mask"], modules)
            finally:
                for path, module in modules.items():
                    qg._replace_module(model, path, module)

        def compare(actual, reference, mask):
            return {
                "all_positions": qg._output_comparison(actual, reference, None),
                "valid_tokens": qg._output_comparison(actual, reference, mask),
            }

        def loss_summary(logits, batch):
            loss = answer_loss(logits, batch)
            sums, lengths = loss["per_example_sum"], loss["answer_lengths"]
            return {
                "token_mean": float(sums.sum() / lengths.sum()),
                "example_mean": float((sums / lengths).mean()),
            }

        try:
            model.eval()
            for original in handle.originals.values():
                original.eval()
            with ExitStack() as stack:
                for module in modules.values():
                    stack.enter_context(module.all_open())
                for batch in batches:
                    source, source_layers = forward(handle.originals, batch)
                    repeated, repeated_layers = forward(handle.originals, batch)
                    mask = batch["attention_mask"]
                    repeat_comparison = {
                        "logits": compare(repeated, source, mask),
                        "layers": {
                            path: compare(repeated_layers[path], source_layers[path], mask)
                            for path in modules
                        },
                    }
                    repeated_loss = loss_summary(repeated, batch)
                    del repeated, repeated_layers
                    reconstructed, reconstructed_layers = forward(dense, batch)
                    factorized, factorized_layers = forward(modules, batch)
                    case = {
                        "example_ids": list(batch["example_ids"]),
                        "input_ids": batch["input_ids"].tolist(),
                        "attention_mask": mask.tolist(),
                        "answer_lengths": list(batch["answer_lengths"]),
                        "answer_loss": {"repeated_source": repeated_loss},
                        "comparisons": {"repeated_source_vs_source": repeat_comparison},
                    }
                    for name, logits in (
                        ("source", source),
                        ("dense", reconstructed),
                        ("factorized", factorized),
                    ):
                        case["answer_loss"][name] = loss_summary(logits, batch)
                    for name, actual, reference, actual_layers, reference_layers in (
                        (
                            "dense_vs_source",
                            reconstructed,
                            source,
                            reconstructed_layers,
                            source_layers,
                        ),
                        (
                            "factorized_vs_source",
                            factorized,
                            source,
                            factorized_layers,
                            source_layers,
                        ),
                        (
                            "factorized_vs_dense",
                            factorized,
                            reconstructed,
                            factorized_layers,
                            reconstructed_layers,
                        ),
                    ):
                        case["comparisons"][name] = {
                            "logits": compare(actual, reference, mask),
                            "layers": {
                                path: compare(actual_layers[path], reference_layers[path], mask)
                                for path in modules
                            },
                        }
                    cases.append(case)
                    del source, reconstructed, factorized, actual, reference, logits
        finally:
            for path, module in modules.items():
                qg._replace_module(model, path, module)
            for module, training in modes:
                module.training = training

    passed = bool(cases) and all(item["passed"] for item in weights.values())
    for case in cases:
        for comparison in case["comparisons"].values():
            passed &= comparison["logits"]["valid_tokens"]["passed"]
            passed &= all(item["valid_tokens"]["passed"] for item in comparison["layers"].values())
    return {
        "tolerances": dict(qg.DIAGNOSTIC_TOLERANCES),
        "weights": weights,
        "cases": cases,
        "passed": bool(passed),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument(
        "--output", type=Path, required=True, help="New directory for proposal JSONs"
    )
    args = parser.parse_args(argv)
    proposal = build_proposal(args.manifest)
    args.output.mkdir(parents=True, exist_ok=False)
    files = {"proposal.json": proposal}
    for run in proposal["runs"]:
        if run["targets"] is not None:
            files[f"{run['formulation']}-targets.json"] = {"targets": run["targets"]}
        files[f"{run['formulation']}-run.json"] = run["run"]
    for name, contents in files.items():
        (args.output / name).write_text(json.dumps(contents, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": "proposal_only", "output": str(args.output.resolve())}))


if __name__ == "__main__":
    main()
