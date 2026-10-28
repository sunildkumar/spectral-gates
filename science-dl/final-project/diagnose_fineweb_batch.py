"""Measure behavioral effects of FP32 batching differences in fitted gates.

Compare the completed microbatch-four diagnostic with its microbatch-one
reference in the same immutable basis. Retain strict failed scalar/logit flags,
measure normalized gate differences, compare valid-token predictions on one
full and one short chunk, and evaluate the complete unchanged LM holdout.
This performs no training or hyperparameter adjustment.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from transformers.trainer_utils import enable_full_determinism

sys.path.insert(0, str(Path(__file__).parent / "experiments/gates/task-learning"))
from full_fitting import runtime, write_json

import qwen_gates as qg
from evaluate_lm import evaluate_lm
from fineweb_lm import load_prepared
from gate_training import file_digest
from multidataset_evaluation import SuiteEvaluator
from next_token_training import ReferencedFactors, TrainingNextTokenCollator
from qwen_recovery import frozen_digest
from validation_monitor import preserve_evaluation_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--physical-gpu", choices=("0", "1"), required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.physical_gpu:
        parser.error("Expose only the declared GPU")
    runtime()
    enable_full_determinism(13)
    profile = json.loads((args.profile / "report.json").read_text())
    comparison = json.loads((args.comparison / "verification.json").read_text())
    if profile["physical_gpu"] != args.physical_gpu:
        raise ValueError("Profile GPU mismatch")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "executed-diagnostic.py").write_bytes(Path(__file__).read_bytes())
    result = {
        "status": "running",
        "optimizer_updates": 0,
        "strict_comparison": {
            "path": str(args.comparison / "verification.json"),
            "sha256": file_digest(args.comparison / "verification.json"),
            "status": comparison["status"],
            "failures": comparison["failures"],
        },
        "acceptance": {
            "max_normalized_gate_error": 1e-4,
            "max_full_lm_ce_error": 1e-5,
            "changed_prefix_predictions": 0,
        },
    }
    started = time.monotonic()
    try:
        codec = ReferencedFactors(
            [(path, entry["path"]) for path, entry in profile["factor_sources"].items()]
        )
        if codec.references != profile["factor_sources"]:
            raise ValueError("Original factor identity changed")
        binding = json.loads(
            (Path(__file__).parent / "experiments/base-evaluation/artifacts.json").read_text()
        )
        baseline = json.loads(Path(binding["baseline_index"]["path"]).read_text())
        prepared = Path(baseline["lm"]["metadata"]["prepared_manifest"]).parent
        data = load_prepared(prepared)
        full_index = next(i for i in range(len(data)) if len(data[i]["input_ids"]) == 512)
        short_index = next(i for i in range(len(data)) if len(data[i]["input_ids"]) < 512)
        rows = [data[full_index], data[short_index]]
        collator = TrainingNextTokenCollator(data.manifest["tokenization"]["pad_token_id"])
        model, tokenizer = qg.load_pretrained()
        model.to("cuda:0").requires_grad_(False)
        evaluator = SuiteEvaluator(
            tokenizer,
            suite_path=binding["suite"]["path"],
            baseline_path=binding["baseline_index"]["path"],
            baseline_sha256=binding["baseline_index"]["sha256"],
            artifact_id=binding["artifact_id"],
            output_dir=args.output / "evaluation",
        )
        handle = codec.load(
            model,
            torch.load(args.comparison / "final/gates.pt", weights_only=True, map_location="cpu"),
        )
        frozen_before = frozen_digest(model)
        reference_profile = json.loads((args.profile / "final-profile.json").read_text())["targets"]
        gate_errors = {
            path: float(
                (module.gates.detach().cpu() - torch.tensor(reference_profile[path]["gates"]))
                .abs()
                .max()
            )
            for path, module in handle.gated_modules().items()
        }

        def prefix_logits():
            values = []
            with preserve_evaluation_state(model), evaluator.numerical_context():
                for row in rows:
                    batch = collator([row])
                    logits = model(
                        input_ids=batch["input_ids"].to("cuda:0"),
                        attention_mask=batch["attention_mask"].to("cuda:0"),
                        use_cache=False,
                    ).logits
                    values.append(logits[:, :-1].cpu())
            return values

        observed = prefix_logits()
        with evaluator.numerical_context():
            lm = evaluate_lm(
                model,
                tokenizer,
                prepared=prepared,
                output_dir=args.output / "lm",
                method="learned",
                handle=handle,
                batch_size=4,
            )
        if frozen_digest(model) != frozen_before:
            raise RuntimeError("Behavioral evaluation changed frozen tensors")
        handle.restore()
        handle = codec.load(
            model,
            torch.load(args.profile / "final/gates.pt", weights_only=True, map_location="cpu"),
        )
        reference = prefix_logits()
        comparisons = []
        for row, a, b in zip(rows, observed, reference, strict=True):
            a, b = a[0], b[0]
            changed = a.argmax(-1) != b.argmax(-1)
            labels = torch.tensor(row["input_ids"][1:], dtype=torch.long)
            ce = lambda logits, labels=labels: float(
                torch.nn.functional.cross_entropy(logits, labels)
            )
            comparisons.append(
                {
                    "example_id": row["example_id"],
                    "valid_targets": len(labels),
                    "maximum_logit_error": float((a - b).abs().max()),
                    "strict_allclose": torch.allclose(a, b, atol=1e-4, rtol=1e-4),
                    "output_atol": 1e-4,
                    "output_rtol": 1e-4,
                    "ce_error": abs(ce(a) - ce(b)),
                    "changed_predictions": int(changed.sum()),
                    "changed_reference_top2_margins": b.topk(2, -1)
                    .values.diff(dim=-1)
                    .abs()
                    .squeeze(-1)[changed]
                    .tolist(),
                }
            )
        events = [
            json.loads(line)
            for line in (args.profile / "evaluation.jsonl").read_text().splitlines()
        ]
        reference_lm = next(
            r["result"]["metrics"]
            for r in events
            if r["status"] == "completed"
            and r["key"]["channel"] == "lm"
            and r["key"]["phase"] == "training"
            and r["key"]["step"] == 10
        )
        ce_error = abs(lm["metrics"]["token_mean_ce"] - reference_lm["token_mean_ce"])
        accepted = (
            max(gate_errors.values()) <= 1e-4
            and ce_error <= 1e-5
            and sum(r["changed_predictions"] for r in comparisons) == 0
            and comparison["frozen_unchanged"]
            and comparison["maximum_ce_error"] <= 1e-5
        )
        result.update(
            status="accepted_roundoff" if accepted else "not_qualified",
            accepted_roundoff=accepted,
            gate_max_errors=gate_errors,
            maximum_normalized_gate_error=max(gate_errors.values()),
            prefix=comparisons,
            lm=lm["metrics"],
            reference_lm=reference_lm,
            full_lm_ce_error=ce_error,
            frozen_unchanged=True,
            interpretation="FP32 batch-shape/reduction differences can be amplified by Adam in tiny-gradient logits; behavioral controls determine scientific acceptance",
        )
    except BaseException as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        result["elapsed_seconds"] = time.monotonic() - started
        write_json(args.output / "diagnosis.json", result)


if __name__ == "__main__":
    main()
