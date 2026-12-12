"""Exercise a supplied frozen campaign's real checkpoint replay on tiny CPU Qwen.

Run this standalone so the frozen implementation cannot be shadowed by modules
already imported by pytest. The optional source argument selects its directory.
No pretrained model, task download, network connection or GPU is used.
"""

import argparse
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    workspace = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(args.source / "vendor/laser/src"))
    sys.path.insert(0, str(workspace))
    sys.path.insert(0, str(args.source))
    sys.path.insert(0, str(Path(__file__).parent))
    import torch
    from test_gate_training import CharacterTokenizer, examples, make_handle
    from test_reporting_rng import sdk_jitter
    from transformers import set_seed

    import supervised_campaign as campaign
    from gate_data import AnswerOnlyCollator
    from gate_training import GateTrainer, RunConfig
    from reporting_rng import compare_payloads, rng_components, synchronous_observer
    from supervised_training import ExposurePolicy

    assert Path(campaign.__file__).resolve().parent == args.source.resolve()
    config = RunConfig(
        initialization_seed=11,
        training_seed=13,
        shuffle_seed=17,
        learning_rate=0.1,
        scheduler="cosine",
        microbatch_size=1,
        accumulation_steps=2,
        max_steps=288,
        optimizer="adam",
        save_steps=72,
        validation_steps=18,
        gradient_checkpointing=True,
    )

    class StopReference(campaign.RecoveryProbe):
        def on_save(self, *a, **kw):
            super().on_save(*a, **kw)
            if self.trainer.state.global_step == 2:
                raise campaign.RecoveryComplete("bounded reference")

    results, finals = {}, {}
    args.output.mkdir(exist_ok=False, parents=True)
    for guarded in (False, True):
        output = args.output / ("guarded" if guarded else "unguarded")
        output.mkdir()
        handle = make_handle()
        set_seed(13)
        probe = StopReference(output)
        trainer = GateTrainer(
            handle=handle,
            run_config=config,
            output_dir=output / "fit",
            train_dataset=examples(4),
            data_collator=AnswerOnlyCollator(CharacterTokenizer()),
            cpu=True,
            validation_hook=lambda model, step: {
                "primary_accuracy": 0.5,
                "token_mean_answer_loss": 1.0,
            },
            selection_policy=ExposurePolicy(),
            callbacks=[probe],
            metric_sink=synchronous_observer(handle.model, sdk_jitter) if guarded else sdk_jitter,
        )
        probe.trainer = trainer
        try:
            trainer.train()
        except campaign.RecoveryComplete:
            pass
        assert trainer.state.global_step == 2 and len(probe.update_seconds) == 2
        payload = torch.load(output / "next.pt", weights_only=True)
        finals[guarded] = payload
        handle.restore()
        replay_handle = make_handle()
        replay = campaign.RecoveryProbe(output, replay=True)
        recovery = GateTrainer(
            handle=replay_handle,
            run_config=config,
            output_dir=output / "recovery",
            train_dataset=examples(4),
            data_collator=AnswerOnlyCollator(CharacterTokenizer()),
            cpu=True,
            validation_hook=lambda model, step: {
                "primary_accuracy": 0.5,
                "token_mean_answer_loss": 1.0,
            },
            selection_policy=ExposurePolicy(),
            callbacks=[replay],
        )
        replay.trainer = recovery
        try:
            recovery.train(resume_from_checkpoint=str(output / "resume-input"))
        except campaign.RecoveryComplete:
            pass
        assert recovery.state.global_step == 2 and len(replay.update_seconds) == 1
        checks = compare_payloads(payload, torch.load(output / "replayed.pt", weights_only=True))
        assert all(value for key, value in checks.items() if key != "rng_sha256")
        assert checks["rng_sha256"] is guarded
        results["guarded" if guarded else "unguarded"] = checks
        recovery.handle.restore()
    assert all(
        value
        for key, value in compare_payloads(finals[False], finals[True]).items()
        if key != "rng_sha256"
    )
    # Hashing/serialization are observations, not RNG corrections.
    before = rng_components()
    torch.save(before, args.output / "observed-rng.pt")
    campaign.tensor_content_digest(before)
    assert compare_payloads(before, rng_components()) == dict.fromkeys(before, True)
    results["source"] = str(args.source.resolve())
    results["scheduler_max_steps"] = 288
    results["optimizer_updates"] = 6
    results["historical_caller_identified"] = False
    (args.output / "result.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
