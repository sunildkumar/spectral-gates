"""Audit full FEVER fine-tuning against the archived Ticket 039 LoRA traces.

Replay per-update FLOPs by removing LoRA's rank-dependent dot products from
the historical counts, then add full backbone weight and input gradients.
Verify the selected checkpoint, fitting order, and separately billed LR pilots.
"""

import argparse
import hashlib
import json
from pathlib import Path

from verify_complete import LEARNED, STEPS, read, require, verify_accuracy, verify_learned

NAME = "full-finetune"
PARAMETERS = 596_049_920
PILOT_RATES = (3e-6, 1e-5, 3e-5)
ADAPTER_PARAMETERS = LEARNED["lora-r1"]
FEVER_SPLIT = "620a31868903a69452d37d8b1222e875dd42374aba273a433ef28dc91384b635"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def replay_fitting(run, original, extent):
    sha = hashlib.sha256()
    total = 0
    for step in range(1, extent + 1):
        name = f"{step:03d}.json"
        costs = [read(original / arm / "step-costs" / name) for arm in ("lora-r1", "lora-r8")]
        rank1, rank8 = [entry["flops"]["forward"] for entry in costs]
        padded_tokens, remainder = divmod(rank8 - rank1, 2 * 7 * ADAPTER_PARAMETERS)
        require(padded_tokens > 0 and not remainder, f"Could not replay LoRA shapes at step {step}")
        dense = rank1 - 2 * ADAPTER_PARAMETERS * padded_tokens
        expected = {"forward": dense, "backward": 2 * dense, "adam_estimate": 16 * PARAMETERS}
        path = run / "step-costs" / name
        record = read(path)
        total += sum(expected.values())
        require(
            record["flops"] == expected
            and record["cumulative_flops"] == total
            and record["input_tokens"] == costs[0]["input_tokens"]
            and record["step"] == step,
            f"Full fitting FLOP or token replay failed at step {step}",
        )
        sha.update(path.read_bytes())
    return total, sha.hexdigest()


def verify(original, followup):
    expected, _ = verify_learned(original, "lora-r1", ADAPTER_PARAMETERS)
    report, summary = verify_learned(followup, NAME, PARAMETERS)
    run = followup / NAME
    total, trace = replay_fitting(run, original, 200)
    require(report["training_flops"] == total, "Full model FLOPs differ from independent replay")
    for field in ("ordered_ids_sha256", "examples_seen", "ordered_input_tokens"):
        require(report[field] == expected[field], f"Full model fitting differs on {field}")
    require(report["split_identity_sha256"] == FEVER_SPLIT, "FEVER split differs")
    checkpoint = run / "fit" / "best" / "model.pt"
    selected = read(checkpoint.with_name("selection.json"))
    require(report["selection"] == selected, "Checkpoint selection metadata differs")
    require(digest(checkpoint) == report["checkpoint_sha256"], "Selected model bytes changed")

    pilots = []
    for i, rate in enumerate(PILOT_RATES):
        folder = followup / f"pilot-{i}"
        path = folder / "result.json"
        candidate = read(path)
        verify_accuracy(candidate["initial"], 2_617)
        require(
            candidate["test"] is None
            and candidate["base_weights_sha256"] == report["base_weights_sha256"]
            and candidate["split_identity_sha256"] == FEVER_SPLIT
            and candidate["config"]["learning_rate"] == rate
            and candidate["config"]["max_steps"] == 20
            and candidate["cosine_horizon"] == 200
            and [row["step"] for row in candidate["curve"]] == [10, 20],
            f"Pilot {i} changed split, initialization, or schedule",
        )
        flops, pilot_trace = replay_fitting(folder, original, 20)
        require(flops == candidate["training_flops"], f"Pilot {i} FLOP total differs")
        pilots.append(
            {
                "learning_rate": rate,
                "selection": candidate["selection"],
                "flops": flops,
                "trace_sha256": pilot_trace,
                "result_sha256": digest(path),
            }
        )
    selected = min(
        pilots,
        key=lambda row: (
            -row["selection"]["primary_score"],
            row["selection"]["selection_ce"],
            row["learning_rate"],
        ),
    )
    require(
        selected["learning_rate"] == report["config"]["learning_rate"]
        and sum(p["flops"] for p in pilots) == report["tuning"]["pilot_total_flops"],
        "Pilot selection or cost does not match the final fit",
    )
    crossing = next((row for row in report["curve"] if row["accuracy"] >= 0.80), None)
    return {
        **summary,
        "split_identity_sha256": FEVER_SPLIT,
        "ordered_ids_sha256": report["ordered_ids_sha256"],
        "examples_seen": report["examples_seen"],
        "ordered_input_tokens": report["ordered_input_tokens"],
        "selected_checkpoint_sha256": report["checkpoint_sha256"],
        "fitting_trace_sha256": trace,
        "validation_steps": STEPS,
        "first_reached_80_percent": crossing,
        "pilots": pilots,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("followup", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.original, args.followup), indent=2, allow_nan=False))
