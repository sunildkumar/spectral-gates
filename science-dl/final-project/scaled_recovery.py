"""Scale fitting documents while retaining the original known-gate experiment.

Acquire nested FineWeb prefix samples with the original eight check documents
unchanged. Generate frozen-teacher targets one microbatch at a time, avoiding
full-vocabulary target files whose disk footprint grows with the dataset.
Separate stages start from saved gates with fresh Adam state because changing
the training dataset invalidates the old runner's exact-resume identity.
"""

import argparse
import json
import math
import os
import re
import time
from dataclasses import replace
from pathlib import Path

import torch
from transformers import TrainerCallback

from continue_qwen_recovery import PARAMETER_CRITERIA, parameter_recovery
from fineweb_recovery import (
    DATASET,
    MAX_TRANSFER,
    RangeReader,
    digest,
    json_digest,
    measure,
    write_json,
)
from gate_training import (
    FullModelOutputMSE,
    GateTrainer,
    LayerOutputMSE,
    RunConfig,
    load_pretrained,
)
from qwen_gates import MODEL, REVISION, load_gates
from qwen_recovery import MODULE_PATH, PROTOCOL, frozen_digest


def behavioral_recovery(key, result):
    """Assess absolute output error separately from gate-coordinate identification.

    The original absolute NMSE bounds are retained without an initial-error ratio.
    A separate, tighter flag labels NMSE <=1e-8 as numerically near zero; passing
    the finite behavioral bound does not imply that stronger numerical agreement.
    """
    objective = "layer" if "-layer-" in key else "full"
    threshold = PROTOCOL[f"{objective}_final_nmse"]
    values = result.get("final")
    if values is None:
        values = {
            "fitting": result["fitting"] if "fitting" in result else result["original_fitting"],
            "check": result["check"],
        }
    partitions = {
        part: {
            "nmse": values[part]["nmse"],
            "threshold": threshold,
            "passed": math.isfinite(values[part]["nmse"])
            and 0 <= values[part]["nmse"] <= threshold,
            "numerically_near_zero": math.isfinite(values[part]["nmse"])
            and 0 <= values[part]["nmse"] <= 1e-8,
        }
        for part in ("fitting", "check")
    }
    return {
        "partitions": partitions,
        "passed": all(row["passed"] for row in partitions.values()),
        "numerically_near_zero": all(row["numerically_near_zero"] for row in partitions.values()),
    }


class StageProgress(TrainerCallback):
    """Persist progress without imposing a GPU wall-time limit."""

    def __init__(self, output):
        self.output, self.started, self.attempted = output, time.monotonic(), 0

    def on_step_begin(self, args, state, control, **kwargs):
        self.attempted += 1
        write_json(
            self.output / "progress.json",
            {
                "attempted_updates": self.attempted,
                "elapsed_seconds": time.monotonic() - self.started,
            },
        )


class OnlineTeacherCollator:
    """Return ordinary full-logit batches using a temporary frozen teacher gate.

    The original Parameter object is restored even on failure, so its optimizer
    references and gradient history are retained. The collator runs in the main
    process, before the student's forward/backward pass. Detached CPU targets
    persist only in the runner's bounded accumulation window.
    """

    def __init__(self, model, objective="full"):
        if objective not in ("layer", "full"):
            raise ValueError("Expected layer or full objective")
        self.objective = objective
        self.model = model
        module = model.get_submodule(MODULE_PATH)
        probability = 0.5 if module.formulation == "independent" else 0.6
        self.teacher_logits = torch.nn.Parameter(
            torch.full_like(module.gate_logits, probability).logit(), requires_grad=False
        )

    @torch.no_grad()
    def __call__(self, rows):
        tensors = [torch.tensor(row["input_ids"], dtype=torch.long) for row in rows]
        lengths = torch.tensor([len(ids) for ids in tensors])
        ids = torch.nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=0)
        mask = (torch.arange(ids.shape[1])[None, :] < lengths[:, None]).long()
        module = self.model.get_submodule(MODULE_PATH)
        student = module.gate_logits
        modes = [(current, current.training) for current in self.model.modules()]
        device = next(self.model.parameters()).device
        captured = {}
        capture = None
        if self.objective == "layer":
            capture = module.register_forward_hook(
                lambda current, args, value: captured.update(
                    layer_inputs=args[0].detach().cpu(),
                    target_outputs=value.detach().cpu(),
                )
            )
        try:
            self.model.eval()
            module.gate_logits = self.teacher_logits
            logits = self.model(
                input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False
            ).logits
            targets = (
                logits.detach().cpu() if self.objective == "full" else captured["target_outputs"]
            )
            if not torch.isfinite(targets).all():
                raise RuntimeError("Nonfinite online teacher")
        finally:
            if capture is not None:
                capture.remove()
            module.gate_logits = student
            for current, training in modes:
                current.training = training
        result = {"example_ids": [row["example_id"] for row in rows]}
        if self.objective == "full":
            return result | {"input_ids": ids, "attention_mask": mask, "target_logits": targets}
        return result | captured | {"valid_mask": mask}


def expanded_manifest(documents, source, original, fitting):
    """Preserve the original split and append new fitting documents by source row."""
    if fitting not in (320, 3200, 32000) or len(documents) != fitting + 8:
        raise ValueError("Expected 320, 3200 or 32000 fitting documents plus eight check documents")
    indexed = {row["document_id"]: row for row in documents}
    hashes = {row["document_id"]: digest(row["text"].encode()) for row in documents}
    if len(indexed) != len(documents) or len(set(hashes.values())) != len(documents):
        raise ValueError("Repeated document ID or content")
    if original["partition_sizes"] != {"fitting": 32, "check": 8}:
        raise ValueError("Expected the original 32/8 split")
    if any(source[key] != original["source"][key] for key in ("dataset", "revision", "shard")):
        raise ValueError("Expanded data source must match the original immutable shard")
    for row in original["documents"]:
        actual = indexed.get(row["document_id"])
        if (
            actual is None
            or actual["source_row"] != row["source_row"]
            or hashes[row["document_id"]] != row["text_sha256"]
        ):
            raise ValueError("Original source document changed or disappeared")
    existing = {row["document_id"] for row in original["documents"]}
    check_ids = set(original["partition_order"]["check"])
    entries = [
        {
            "document_id": row["document_id"],
            "source_row": row["source_row"],
            "text_sha256": hashes[row["document_id"]],
            "partition": "check" if row["document_id"] in check_ids else "fitting",
        }
        for row in documents
    ]
    return {
        "version": 2,
        "parent_manifest_sha256": json_digest(original),
        "source": source,
        "partition_sizes": {"fitting": fitting, "check": 8},
        "tokenization": original["tokenization"],
        "documents": entries,
        "partition_order": {
            "fitting": original["partition_order"]["fitting"]
            + [row["document_id"] for row in documents if row["document_id"] not in existing],
            "check": original["partition_order"]["check"],
        },
    }


def prepare(original_dir, output, fitting):
    """Read a bounded shard prefix and at most 1 GiB of bodies; save exact prefixes."""
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    original = json.loads((original_dir / "manifest.json").read_text())
    source = original["source"]
    revision, shard = source["revision"], source["shard"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision) or not re.fullmatch(
        r"sample/10BT/[0-9_]+\.parquet", shard
    ):
        raise ValueError("Expected the pinned FineWeb shard")
    output.mkdir(parents=True, exist_ok=False)
    reader = RangeReader(f"https://huggingface.co/datasets/{DATASET}/resolve/{revision}/{shard}")
    documents, seen_ids, seen_hashes = [], set(), set()
    inspected = 0
    row_cap = max(4096, 2 * (fitting + 8))
    for batch in pq.ParquetFile(reader).iter_batches(batch_size=256, columns=["id", "text"]):
        for row in batch.to_pylist():
            inspected += 1
            text_hash = digest(row["text"].encode())
            if row["text"].strip() and row["id"] not in seen_ids and text_hash not in seen_hashes:
                documents.append(
                    {"document_id": row["id"], "source_row": inspected - 1, "text": row["text"]}
                )
                seen_ids.add(row["id"])
                seen_hashes.add(text_hash)
            if len(documents) == fitting + 8 or inspected == row_cap:
                break
        if len(documents) == fitting + 8 or inspected == row_cap:
            break
    source = {
        **source,
        "rows_inspected": inspected,
        "row_cap": row_cap,
        "body_bytes_transferred": reader.transferred,
        "transfer_cap_bytes": MAX_TRANSFER,
    }
    manifest = expanded_manifest(documents, source, original, fitting)
    write_json(output / "documents.json", documents)
    write_json(output / "manifest.json", manifest)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    rows = [
        {
            "example_id": document["document_id"],
            "partition": entry["partition"],
            "input_ids": tokenizer(
                document["text"], add_special_tokens=False, truncation=True, max_length=64
            )["input_ids"],
        }
        for document, entry in zip(documents, manifest["documents"], strict=True)
    ]
    if any(not row["input_ids"] for row in rows):
        raise ValueError("Empty document prefix")
    original_tokens = {
        row["example_id"]: row
        for row in json.loads((original_dir / "tokens.json").read_text())["rows"]
    }
    if any(row != original_tokens[row["example_id"]] for row in rows[:40]):
        raise ValueError("Original token prefixes or partitions changed")
    write_json(
        output / "tokens.json",
        {
            "manifest_sha256": json_digest(manifest),
            "rows_sha256": json_digest(rows),
            "rows": rows,
        },
    )


def load_scaled_rows(data_dir):
    """Recheck text, tokens, parent/source identities and persisted assignments."""
    from transformers import AutoTokenizer

    manifest = json.loads((data_dir / "manifest.json").read_text())
    documents = json.loads((data_dir / "documents.json").read_text())
    payload = json.loads((data_dir / "tokens.json").read_text())
    if (
        payload["manifest_sha256"] != json_digest(manifest)
        or payload["rows_sha256"] != json_digest(payload["rows"])
        or manifest["tokenization"]["revision"] != REVISION
    ):
        raise ValueError("Scaled dataset identity mismatch")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    if len(documents) != len(manifest["documents"]) or len(documents) != len(payload["rows"]):
        raise ValueError("Incomplete scaled dataset")
    for document, entry, row in zip(documents, manifest["documents"], payload["rows"], strict=True):
        if (
            document["document_id"] != entry["document_id"]
            or entry["document_id"] != row["example_id"]
            or document["source_row"] != entry["source_row"]
            or digest(document["text"].encode()) != entry["text_sha256"]
            or entry["partition"] != row["partition"]
            or tokenizer(
                document["text"], add_special_tokens=False, truncation=True, max_length=64
            )["input_ids"]
            != row["input_ids"]
        ):
            raise ValueError("Scaled source/token prefix changed")
    return manifest, payload


def train_stage(data_dir, original_run, previous_run, output, steps=400, previous_data_dir=None):
    """Fit unresolved cases on expanded data with explicit fresh optimizer state."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise ValueError("Expose physical GPU 1 only")
    previous = json.loads((previous_run / "report.json").read_text())
    if (
        previous.get("status") != "completed"
        or not isinstance(previous.get("recoveries"), dict)
        or not previous["recoveries"]
    ):
        raise ValueError(
            "Previous stage must be completed and contain recovery results; "
            "incomplete predecessors can omit unresolved cases"
        )
    manifest, payload = load_scaled_rows(data_dir)
    original_report = json.loads((original_run / "report.json").read_text())
    if (
        manifest
        != expanded_manifest(
            json.loads((data_dir / "documents.json").read_text()),
            manifest["source"],
            original_report["data_manifest"],
            manifest["partition_sizes"]["fitting"],
        )
        or json_digest(payload["rows"][:40]) != original_report["tokens_sha256"]
    ):
        raise ValueError("Expanded split or original prefixes disagree with original run")
    output.mkdir(parents=True, exist_ok=False)
    budget = StageProgress(output)
    report = {
        "status": "started",
        "parameter_criteria": PARAMETER_CRITERIA,
        "behavioral_criteria": {
            "layer_nmse_max": PROTOCOL["layer_final_nmse"],
            "full_nmse_max": PROTOCOL["full_final_nmse"],
            "numerically_near_zero_nmse_max": 1e-8,
            "initial_error_ratio_required": False,
            "gate_coordinate_identification_required": False,
        },
        "manifest": manifest,
        "tokens_sha256": payload["rows_sha256"],
        "maximum_updates_per_case": steps,
        "checkpoint_interval_updates": max(100, math.ceil(steps / 4)),
        "evaluation_batch_size": 8,
        "evaluation_target_bytes_max": 8 * 64 * 151936 * 4,
        "gpu_seconds_limit": None,
        "optimizer": "fresh Adam; new dataset starts a new stage, not exact resume",
        "original_report_sha256": digest((original_run / "report.json").read_bytes()),
        "previous_report_sha256": digest((previous_run / "report.json").read_bytes()),
        "source_sha256": {
            name: digest((Path(__file__).parent / name).read_bytes())
            for name in (
                "scaled_recovery.py",
                "continue_qwen_recovery.py",
                "qwen_recovery.py",
                "fineweb_recovery.py",
                "gate_training.py",
                "qwen_gates.py",
                "spectral_gating.py",
            )
        },
        "recoveries": {},
        "previous_stage_assessment": {},
    }
    write_json(output / "report.json", report)
    previous_parts = None
    if previous_data_dir is not None:
        _, previous_payload = load_scaled_rows(previous_data_dir)
        if previous_payload["rows_sha256"] != previous["tokens_sha256"]:
            raise ValueError("Previous-stage fitting data identity mismatch")
        previous_parts = {
            part: [row for row in previous_payload["rows"] if row["partition"] == part]
            for part in ("fitting", "check")
        }
        report["previous_data_tokens_sha256"] = previous_payload["rows_sha256"]
    cases = {
        key: previous_run / key / "final/gates.pt"
        for key, result in previous["recoveries"].items()
        if previous_parts is not None or not behavioral_recovery(key, result)["passed"]
    }
    if previous_parts is not None:
        # Assess likely recovered cases first, before spending time training a
        # case whose existing fitting/check errors already exceed the bound.
        cases = dict(
            sorted(
                cases.items(),
                key=lambda item: (
                    not behavioral_recovery(item[0], previous["recoveries"][item[0]])["passed"]
                ),
            )
        )
    # Include an original projection case only if its outputs remain outside the
    # absolute bound. Different gates alone do not require another training stage.
    if manifest["partition_sizes"]["fitting"] == 320:
        cases.update(
            {
                key: original_run / key / "final/gates.pt"
                for key, result in original_report["recoveries"].items()
                if key.startswith("independent-layer-")
                and not behavioral_recovery(key, result)["passed"]
            }
        )
    try:
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model, _ = load_pretrained()
        model.to("cuda:0").eval()
        try:
            for key, checkpoint in cases.items():
                handle = load_gates(
                    model, torch.load(checkpoint, map_location="cpu", weights_only=True)
                )
                try:
                    module = handle.gated_modules()[MODULE_PATH]
                    teacher = (
                        torch.full_like(module.gates, 0.5)
                        if module.formulation == "independent"
                        else torch.sigmoid(
                            (
                                0.6 * (len(module.gates) + 1)
                                - torch.arange(1, len(module.gates) + 1, device=module.gates.device)
                            )
                            / module.temperature
                        )
                    ).detach()
                    objective_name = "layer" if "-layer-" in key else "full"
                    collator = OnlineTeacherCollator(model, objective_name)
                    objective = (
                        LayerOutputMSE(MODULE_PATH)
                        if objective_name == "layer"
                        else FullModelOutputMSE()
                    )
                    if previous_parts is not None:
                        prior_before = frozen_digest(model)
                        prior_final = {
                            part: measure(model, rows, objective, collator, batch_size=8)
                            for part, rows in previous_parts.items()
                        }
                        prior_after = frozen_digest(model)
                        if prior_before != prior_after:
                            raise RuntimeError("Frozen state changed during stage assessment")
                        assessment = behavioral_recovery(key, {"final": prior_final})
                        report["previous_stage_assessment"][key] = {
                            "final": prior_final,
                            "behavioral_recovery": assessment,
                            "parameters": parameter_recovery(module, teacher),
                            "checkpoint_sha256": digest(checkpoint.read_bytes()),
                            "frozen_sha256_before": prior_before,
                            "frozen_sha256_after": prior_after,
                        }
                        write_json(output / "report.json", report)
                        if assessment["passed"]:
                            continue
                    parts = {
                        part: [row for row in payload["rows"] if row["partition"] == part]
                        for part in ("fitting", "check")
                    }
                    # Keep the original fitting subset for comparable behavioral curves.
                    curve_rows = parts["fitting"][:32]
                    before = frozen_digest(model)
                    initial = parameter_recovery(module, teacher)
                    config = RunConfig(
                        **json.loads((original_run / key / "checkpoint-200/run.json").read_text())[
                            "config"
                        ]
                    )
                    config = replace(
                        config,
                        max_steps=steps,
                        validation_steps=50,
                        save_steps=max(100, math.ceil(steps / 4)),
                    )

                    def fitting_curve(
                        current_model,
                        step,
                        known=teacher,
                        subset=curve_rows,
                        current_collator=collator,
                        current_objective=objective,
                    ):
                        parameters = parameter_recovery(
                            current_model.get_submodule(MODULE_PATH), known
                        )
                        values = measure(
                            current_model,
                            subset,
                            current_objective,
                            current_collator,
                            batch_size=8,
                        )
                        return {
                            **{
                                f"parameters/{name}": value
                                for name, value in parameters.items()
                                if isinstance(value, (int, float))
                            },
                            **{f"original_fitting/{name}": value for name, value in values.items()},
                        }

                    trainer = GateTrainer(
                        handle=handle,
                        run_config=config,
                        train_dataset=parts["fitting"],
                        data_collator=collator,
                        objective=objective,
                        output_dir=output / key,
                        callbacks=[budget],
                        validation_hook=fitting_curve,
                        metadata={
                            "source_checkpoint": str(checkpoint),
                            "source_checkpoint_sha256": digest(checkpoint.read_bytes()),
                            "tokens_sha256": payload["rows_sha256"],
                            "parameter_criteria": PARAMETER_CRITERIA,
                            "teacher": "independent gates .5 or cutoff .6*(rank+1), temperature 2",
                        },
                    )
                    trainer.train()
                    after = frozen_digest(model)
                    if before != after:
                        raise RuntimeError("Frozen state changed in data expansion stage")
                    trainer.save_model(output / key / "final")
                    result = {
                        "initial_parameters": initial,
                        "final_parameters": parameter_recovery(module, teacher),
                        "fitting": measure(
                            model, parts["fitting"], objective, collator, batch_size=8
                        ),
                        "check": measure(model, parts["check"], objective, collator, batch_size=8),
                        "original_fitting": measure(
                            model, curve_rows, objective, collator, batch_size=8
                        ),
                        "steps": trainer.state.global_step,
                        "frozen_sha256_before": before,
                        "frozen_sha256_after": after,
                        "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
                        "peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
                    }
                    result["behavioral_recovery"] = behavioral_recovery(key, result)
                    report["recoveries"][key] = result
                    write_json(output / "report.json", report)
                finally:
                    handle.restore()
        finally:
            model.cpu()
        report["status"] = "completed"
        report["passed"] = all(
            result["behavioral_recovery"]["passed"] for result in report["recoveries"].values()
        )
        parameters = {
            key: result["parameters"] for key, result in report["previous_stage_assessment"].items()
        } | {key: result["final_parameters"] for key, result in report["recoveries"].items()}
        report["parameter_identification_passed"] = all(
            value["passed"] for value in parameters.values()
        )
    except BaseException as error:
        report.update(
            status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            error=f"{type(error).__name__}: {error}",
        )
        raise
    finally:
        report["elapsed_seconds"] = time.monotonic() - budget.started
        report["attempted_updates"] = budget.attempted
        write_json(output / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    acquisition = subparsers.add_parser("prepare")
    acquisition.add_argument("--original-data", type=Path, required=True)
    acquisition.add_argument("--output", type=Path, required=True)
    acquisition.add_argument("--fitting", type=int, choices=(320, 3200, 32000), required=True)
    training = subparsers.add_parser("train")
    for name in ("data-dir", "original-run", "previous-run", "output"):
        training.add_argument(f"--{name}", type=Path, required=True)
    training.add_argument("--steps", type=int, default=400)
    training.add_argument(
        "--previous-data-dir",
        type=Path,
        help="Re-evaluate all previous fitting/check inputs before deciding which cases continue",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Keep raw text, tokens and checkpoints outside Git")
    if args.command == "prepare":
        prepare(args.original_data, output, args.fitting)
    else:
        if args.steps < 1:
            raise ValueError("Optimizer-step count must be positive")
        train_stage(
            args.data_dir,
            args.original_run,
            args.previous_run,
            output,
            args.steps,
            args.previous_data_dir,
        )


if __name__ == "__main__":
    main()
