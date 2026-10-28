"""Replay one pretrained FineWeb update from a retained diagnostic checkpoint.

The original profile's loss, learning rate and every target's gate/gradient/update
diagnostic provide an uninterrupted reference. A separate output directory
retains the resumed update, optimizer/data restoration and LM callback journal.
Additional LM measurements are verification events, not new scientific results.
The profile and its factor files remain immutable.
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

from transformers import TrainerCallback

sys.path.insert(0, str(Path(__file__).parent / "experiments/gates/task-learning"))
from full_fitting import install_configured, runtime, target_configuration, write_json

import qwen_gates as qg
from fineweb_lm import load_prepared
from gate_training import GateTrainer, NextTokenCrossEntropy, RunConfig, file_digest
from multidataset_evaluation import SuiteEvaluator
from next_token_training import (
    LMSelectionMonitor,
    PreparedTrainingDataset,
    ReferencedFactors,
    TrainingNextTokenCollator,
)
from qwen_recovery import frozen_digest


class OneUpdate(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        control.should_training_stop = True


class ResumeMonitor(LMSelectionMonitor):
    """Exercise the live LM channel at verification start/end without downstream."""

    def on_train_begin(self, args, state, control, **kwargs):
        if self.trainer.control_state != self.expected_control_state:
            raise RuntimeError("LM stopping state was not restored before evaluation")
        if self.trainer.selection != self.expected_selection:
            raise RuntimeError("LM selection was not restored before evaluation")
        self.measure(channels=("lm",))

    def on_train_end(self, args, state, control, **kwargs):
        self.measure(channels=("lm",))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--physical-gpu", choices=("0", "1"), required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.physical_gpu:
        parser.error("Expose only the declared physical GPU")
    runtime()
    report = json.loads((args.profile / "report.json").read_text())
    if report["status"] != "profile_complete" or report["physical_gpu"] != args.physical_gpu:
        raise ValueError("Expected a completed profile on this GPU")
    for name, digest in report["sources"].items():
        if file_digest(Path(__file__).parent / name) != digest:
            raise ValueError(f"Profile source changed before resume replay: {name}")
    config = RunConfig(**report["config"])
    checkpoint = args.profile / "checkpoint-5"
    run_identity = json.loads((checkpoint / "run.json").read_text())
    saved_runner = json.loads((checkpoint / "runner.json").read_text())
    previous_journal = file_digest(args.profile / "evaluation.jsonl")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "executed-verifier.py").write_bytes(Path(__file__).read_bytes())
    prefix = "".join(
        line + "\n"
        for line in (args.profile / "evaluation.jsonl").read_text().splitlines()
        if json.loads(line).get("key", {}).get("step", 0) <= 5
    ).encode()
    (args.output / "evaluation.jsonl").write_bytes(prefix)
    result = {
        "status": "running",
        "profile": str(args.profile.resolve()),
        "checkpoint": str(checkpoint.resolve()),
        "verification_updates": 1,
        "source_sha256": file_digest(__file__),
    }
    started = time.monotonic()
    try:
        # The baseline binding supplies the original prepared directory; tokenizer
        # cache locations are unrelated to the training-data path.
        binding = json.loads(
            (Path(__file__).parent / "experiments/base-evaluation/artifacts.json").read_text()
        )
        baseline = json.loads(Path(binding["baseline_index"]["path"]).read_text())
        prepared = Path(baseline["lm"]["metadata"]["prepared_manifest"]).parent
        data = load_prepared(prepared)
        target_args = argparse.Namespace(
            targets=Path(
                report["factor_sources"][next(iter(report["factor_sources"]))]["path"]
            ).parent.parent
            / f"{report['formulation']}-targets.json"
        )
        targets, sources = target_configuration(target_args)
        codec = ReferencedFactors(sources)
        if codec.references != report["factor_sources"]:
            raise ValueError("Profile factor sources changed")
        model, tokenizer = qg.load_pretrained()
        model.to("cuda:0").requires_grad_(False)
        handle = install_configured(model, targets, sources)
        frozen_before = frozen_digest(model)
        trainer = GateTrainer(
            handle=handle,
            run_config=config,
            train_dataset=PreparedTrainingDataset(data, prepared / "manifest.json"),
            data_collator=TrainingNextTokenCollator(
                tokenizer.pad_token_id or tokenizer.eos_token_id
            ),
            objective=NextTokenCrossEntropy(),
            output_dir=args.output,
            metadata=run_identity["metadata"],
            checkpoint_io=codec,
        )
        evaluator = SuiteEvaluator(
            tokenizer,
            suite_path=binding["suite"]["path"],
            baseline_path=binding["baseline_index"]["path"],
            baseline_sha256=binding["baseline_index"]["sha256"],
            artifact_id=binding["artifact_id"],
            output_dir=args.output / "evaluation",
            batch_size=4,
            lm_batch_size=4,
        )
        monitor = ResumeMonitor(
            evaluator,
            history_path=args.output / "evaluation.jsonl",
            lm_interval=100,
            downstream_interval=100,
        ).bind(trainer)
        monitor.expected_control_state = saved_runner["control_state"]
        monitor.expected_selection = saved_runner["selection"]
        trainer.add_callback(monitor)
        trainer.add_callback(OneUpdate())
        trainer.train(resume_from_checkpoint=str(checkpoint))
        trainer.save_model(args.output / "final")
        if trainer.state.global_step != 6:
            raise RuntimeError("Expected exactly one resumed optimizer update")
        original_metrics = [
            json.loads(line) for line in (args.profile / "metrics.jsonl").read_text().splitlines()
        ]
        reference = next(
            r
            for r in original_metrics
            if r.get("train/step") == 6 and "train/window_valid_targets" in r
        )
        actual_metrics = [
            json.loads(line) for line in (args.output / "metrics.jsonl").read_text().splitlines()
        ]
        actual = next(
            r
            for r in actual_metrics
            if r.get("train/step") == 6 and "train/window_valid_targets" in r
        )
        fields = [
            "train/loss",
            "train/learning_rate",
            "train/gradient_norm",
            "train/window_valid_targets",
            "train/valid_targets_seen",
        ]
        fields += [key for key in reference if key.startswith("model.layers.")]
        differences = {key: abs(actual[key] - reference[key]) for key in fields}
        mismatches = [
            key
            for key in fields
            if not math.isclose(actual[key], reference[key], rel_tol=1e-5, abs_tol=1e-7)
        ]
        if mismatches:
            raise RuntimeError(
                "Resumed update differs from uninterrupted profile: " + ", ".join(mismatches)
            )
        if trainer.committed_examples != saved_runner["data_position"]["committed_examples"] + 64:
            raise RuntimeError("Resumed data cursor advanced incorrectly")
        if frozen_digest(model) != frozen_before:
            raise RuntimeError("Resume changed frozen tensors")
        if file_digest(args.profile / "evaluation.jsonl") != previous_journal:
            raise RuntimeError("Verification modified the original journal")
        events = [r for r in monitor.journal.read() if r["status"] == "completed"]
        if {r["key"]["step"] for r in events} != {0, 5, 6}:
            raise RuntimeError("Resume LM callback did not evaluate the active steps")
        if not (args.output / "evaluation.jsonl").read_bytes().startswith(prefix):
            raise RuntimeError("Resume damaged earlier callback events")
        if trainer.control_state["lm_selection"]["last_step"] != 6:
            raise RuntimeError("LM stopping state did not advance")
        result.update(
            status="passed",
            compared_scalar_diagnostics=len(fields),
            maximum_absolute_diagnostic_error=max(differences.values()),
            differences=differences,
            data_position=trainer.data_position(),
            control_state=trainer.control_state,
            saved_control_state=saved_runner["control_state"],
            selection=trainer.selection,
            frozen_unchanged=True,
            original_journal_unchanged=True,
            previous_callback_records_preserved=True,
            exact_diagnostic_equality=all(error == 0 for error in differences.values()),
            callback_lm={
                str(r["key"]["step"]): r["result"]["metrics"]
                for r in events
                if r["key"]["channel"] == "lm"
            },
        )
    except BaseException as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        result["elapsed_seconds"] = time.monotonic() - started
        write_json(args.output / "verification.json", result)


if __name__ == "__main__":
    main()
