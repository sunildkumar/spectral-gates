"""Rescore fixed historical references with the current evaluation metadata.

The original shared scorer is unchanged, but added coverage/count fields change
the evaluation-entry source hash. Replay fixed checkpoints rather than declaring
those different metadata hashes compatible. No fitting or configuration search
occurs, and the reserved test partition is never opened.
"""

import argparse
import json
import sys
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch
from full_fitting import runtime, source_hashes, write_json
from prepare_all_mlp import snapshot

import gate_evaluation as ge
import qwen_gates as qg
from qwen_recovery import frozen_digest
from task_learning import MANIFEST

HERE = Path(__file__).parent


class SavedFactorLASER(ge.Qwen3SVD):
    """Use the original adapter's dense truncation with validated saved factors."""

    def __init__(self, model, layer, projection, *, factor_checkpoint):
        path = f"model.layers.{layer}.mlp.{projection}"
        checkpoint = torch.load(factor_checkpoint, map_location="cpu", weights_only=True)
        if checkpoint["manifest"]["module_paths"] != [path]:
            raise ValueError("LASER factor checkpoint must contain exactly its target")
        entry = checkpoint["manifest"]["targets"][0]
        state = checkpoint["targets"][path]["state_dict"]
        module = model.get_submodule(path)
        qg._validate_artifact(module, {"state_dict": state, "provenance": entry["provenance"]})
        if entry["provenance"]["spectrum_scale"] != 1:
            raise ValueError("LASER reference requires original unscaled factors")
        self.model, self.name = model, f"{path}.weight"
        self.parameter = module.weight
        self.original = self.parameter.detach().clone()
        self.u, self.s, self.vh = (state[key].to(self.parameter.device) for key in ("U", "s", "Vh"))
        self.driver = entry["provenance"]["driver"]
        self.relative_error = entry["provenance"]["relative_error"]
        self.seconds = 0.0  # No SVD is recomputed; factor loading is separate overhead.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--formulation", choices=("independent", "cutoff"), required=True)
    args = parser.parse_args()
    runtime()
    output = args.root / "references" / args.formulation
    output.mkdir(parents=True, exist_ok=False)
    snapshot(
        output / "executed-source",
        [
            str(Path(__file__).relative_to(Path(qg.__file__).parent)),
        ],
    )
    composition = json.loads((HERE / "composition/artifacts.json").read_text())
    pair = composition["formulations"][args.formulation]
    joint = json.loads((HERE / "joint/artifacts.json").read_text())["runs"][args.formulation]
    checkpoints = {
        "layer26": pair["sources"][0],
        "layer27": pair["sources"][1],
        "separate_pair": pair["combined"],
        "joint_pair": {
            "path": str(Path(joint["directory"]) / "best-fitting-gates.pt"),
            "sha256": joint["checkpoints"]["best-fitting-gates.pt"],
        },
    }
    names = (["base", "laser"] if args.formulation == "independent" else []) + list(checkpoints)
    model, tokenizer = qg.load_pretrained()
    model.to("cuda:0").eval().requires_grad_(False)
    before = frozen_digest(model)
    report = {"scores": {}, "sources": checkpoints, "source_sha256": source_hashes()}
    report["laser_factor_source"] = pair["sources"][1]
    for name in names:
        handle = None
        if name in checkpoints:
            checkpoint = checkpoints[name]
            if ge.file_digest(checkpoint["path"]) != checkpoint["sha256"]:
                raise RuntimeError("Historical checkpoint bytes changed")
            handle = qg.load_gates(
                model,
                torch.load(checkpoint["path"], map_location="cpu", weights_only=True),
            )
        try:
            # The evaluator constructs its adapter internally. Scope this factory
            # substitution to the one LASER call; candidate() remains unchanged.
            factory = (
                patch.object(
                    ge,
                    "Qwen3SVD",
                    partial(SavedFactorLASER, factor_checkpoint=pair["sources"][1]["path"]),
                )
                if name == "laser"
                else nullcontext()
            )
            with factory:
                result = ge.evaluate_partition(
                    model,
                    tokenizer,
                    manifest_path=MANIFEST,
                    dataset_path=args.dataset,
                    partition="validation",
                    output_dir=output / name,
                    method=name if name in ("base", "laser") else "learned",
                    handle=handle,
                    laser={"layer": 27, "projection": "up_proj", "fraction": 0.8}
                    if name == "laser"
                    else None,
                    batch_size=16,
                )
            metadata = result["metadata"]
            metadata.pop("example_ids")
            report["scores"][name] = {
                "metrics": result["metrics"],
                "metadata": metadata,
                "correct": result["metrics"]["correct_count"],
                "rows_sha256": ge.file_digest(output / name / "examples.jsonl"),
                "used_for_selection": False,
            }
        finally:
            if handle:
                handle.restore()
        if frozen_digest(model) != before:
            raise RuntimeError("Reference scoring changed the frozen backbone")
        write_json(output / "report.json", report)
        print(f"Fixed reference completed: {args.formulation}/{name}", flush=True)
    report["source_frozen_unchanged"] = True
    report["status"] = "completed"
    write_json(output / "report.json", report)


if __name__ == "__main__":
    main()
