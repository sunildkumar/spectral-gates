"""Replay one update from an all-target checkpoint without changing fitted results.

A fresh model and the shared Trainer restore factors, gates, optimizer, scheduler,
RNG and data cursor from a retained checkpoint. One additional update verifies
finite per-target gradients, gate-only optimization and frozen state. This probe
has its own output directory, records its exposure and never replaces a selected
scientific checkpoint or uses validation.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch
from full_fitting import data_identity, runtime, source_hashes, write_json
from transformers import TrainerCallback

import gate_evaluation as ge
import qwen_gates as qg
from gate_data import AnswerOnlyCollator
from gate_training import GateTrainer, RunConfig
from qwen_recovery import frozen_digest


class OneUpdate(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        control.should_training_stop = True
        control.should_save = False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runtime()
    args.output.mkdir(parents=True, exist_ok=False)
    identity = json.loads((args.checkpoint / "run.json").read_text())
    runner = json.loads((args.checkpoint / "runner.json").read_text())
    examples, _ = data_identity(args.dataset)
    model, tokenizer = qg.load_pretrained()
    model.to("cuda:0").eval().requires_grad_(False)
    source = frozen_digest(model)
    saved = torch.load(args.checkpoint / "gates.pt", map_location="cpu", weights_only=True)
    handle = qg.load_gates(model, saved)
    frozen = frozen_digest(model)
    before = {
        path: envelope["state_dict"]["gate_logits"].clone()
        for path, envelope in saved["targets"].items()
    }
    exact = all(
        torch.equal(module.gate_logits.detach().cpu(), before[path])
        for path, module in handle.gated_modules().items()
    )
    del saved
    trainer = GateTrainer(
        handle=handle,
        run_config=RunConfig(**identity["config"]),
        train_dataset=examples,
        data_collator=AnswerOnlyCollator(tokenizer, revision=qg.REVISION, max_length=2048),
        output_dir=args.output,
        metadata=identity["metadata"],
        callbacks=[OneUpdate()],
    )
    trainer.train(resume_from_checkpoint=str(args.checkpoint))
    handle = trainer.handle
    paths = [
        f"model.layers.{layer}.mlp.{projection}"
        for layer in range(model.config.num_hidden_layers)
        for projection in qg.PROJECTIONS
    ]
    optimized = {
        id(parameter) for group in trainer.optimizer.param_groups for parameter in group["params"]
    }
    checks = {
        "exact_all_target_gate_reload": exact,
        "exact_target_coverage": handle.module_paths == paths and len(paths) == 84,
        "one_resumed_update": trainer.state.global_step == runner["global_step"] + 1,
        "data_position_advanced": trainer.committed_examples
        > runner["data_position"]["committed_examples"],
        "gate_only_optimizer": optimized
        == {id(parameter) for _, parameter in handle.gate_parameters()},
        "frozen_state_unchanged": frozen_digest(model) == frozen,
        "finite_gradients": all(
            torch.isfinite(torch.tensor(trainer.last_record[f"{path}/gradient_norm"]))
            for path in paths
        ),
    }
    report = {
        "checks": checks,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": ge.file_digest(args.checkpoint / "gates.pt"),
        "updates": 1,
        "input_tokens": trainer.input_tokens,
        "answer_tokens": trainer.answer_tokens,
        "examples": trainer.session_examples,
        "position": trainer.data_position(),
        "source_sha256": source_hashes()
        | {str(Path(__file__).relative_to(Path(qg.__file__).parent)): ge.file_digest(__file__)},
    }
    handle.restore()
    report["checks"]["source_frozen_unchanged"] = frozen_digest(model) == source
    report["passed"] = all(report["checks"].values())
    write_json(args.output / "report.json", report)
    if not report["passed"]:
        raise RuntimeError("All-target resume probe failed; DO NOT MERGE")


if __name__ == "__main__":
    main()
