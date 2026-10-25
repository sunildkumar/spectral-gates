"""Identify the source of numerical error in Qwen spectral reconstruction.

Compare pretrained-model logits with two implementations of its selected MLP
weights: dense linear layers reconstructed as U diag(s) Vh, and spectral layers
that multiply by the SVD factors separately with every gate set to one. Comparing
these paths separates SVD reconstruction error from differences introduced by
the factorized forward pass. Repeated original-model passes also check whether
the reference outputs are deterministic.

Read token IDs, attention masks, target settings, and thresholds from
results/qwen-gates/verification.json, produced by qwen_gates.py. Write errors
for all positions and valid tokens to results/qwen-gates/numerical-isolation.json,
including counts and examples of threshold violations.

Run from science-dl/final-project. The script loads cached Qwen3-0.6B Base weights
on logical cuda:0 and checks three input cases with at most 64 input tokens.
See QWEN_GATES.md for environment setup, commands, and interpretation.
"""

import argparse
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path

import torch
from torch import nn


def main():
    """Compare original, dense-reconstructed, and factorized model outputs on saved inputs."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--allow-pretrained-cuda",
        action="store_true",
        help="Load cached pretrained weights and run comparisons on logical cuda:0",
    )
    args = parser.parse_args()
    if not args.allow_pretrained_cuda:
        parser.error("Pass --allow-pretrained-cuda to load cached weights and run CUDA comparisons")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from transformers import AutoModelForCausalLM

    import qwen_gates as qg

    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    original_report = json.loads(Path("results/qwen-gates/verification.json").read_text())
    recorded_cases = original_report["cases"]
    if (
        len(recorded_cases) != 3
        or sum(len(row) for case in recorded_cases.values() for row in case["input_ids"]) > 64
    ):
        raise ValueError("Expected the three bounded verification cases, at most 64 input tokens")
    if any(case["tolerances"] != qg.DIAGNOSTIC_TOLERANCES for case in recorded_cases.values()):
        raise ValueError("verification.json uses different numerical thresholds")
    manifest = original_report["manifest"]
    if manifest["model"] != qg.MODEL or manifest["model_revision"] != qg.REVISION:
        raise ValueError("verification.json targets a different base model or revision")
    targets = [qg.GateTarget(**entry["target"]) for entry in manifest["targets"]]
    if not 1 <= len(targets) <= 2:
        raise ValueError("verification.json must select one or two projections")
    model = (
        AutoModelForCausalLM.from_pretrained(
            qg.MODEL,
            revision=qg.REVISION,
            torch_dtype=torch.float32,
            attn_implementation="eager",
            local_files_only=True,
        )
        .to("cuda:0")
        .eval()
    )
    cases = {
        name: (
            torch.tensor(case["input_ids"], device="cuda:0"),
            torch.tensor(case["attention_mask"], device="cuda:0"),
        )
        for name, case in recorded_cases.items()
    }

    def run_all():
        """Return logits for each saved input case using the model's current projections."""
        with torch.no_grad():
            return {
                name: model(input_ids=ids, attention_mask=mask, use_cache=False).logits.detach()
                for name, (ids, mask) in cases.items()
            }

    def compare(actual, reference, mask):
        """Summarize logit differences and locate elements exceeding atol + rtol * abs(reference)."""
        diff = (actual - reference).abs()
        threshold = (
            qg.DIAGNOSTIC_TOLERANCES["output_atol"]
            + qg.DIAGNOSTIC_TOLERANCES["output_rtol"] * reference.abs()
        )
        bad = diff > threshold
        entries = []
        for row, pos, vocab in bad.nonzero()[:8].tolist():
            entries.append(
                {
                    "batch": row,
                    "position": pos,
                    "vocabulary_index": vocab,
                    "valid_token": bool(mask[row, pos]),
                    "reference_logit": float(reference[row, pos, vocab]),
                    "absolute_difference": float(diff[row, pos, vocab]),
                    "tolerance": float(threshold[row, pos, vocab]),
                }
            )
        return {
            "all_positions": qg._output_comparison(actual, reference, None),
            "valid_tokens": qg._output_comparison(actual, reference, mask),
            "failing_elements": int(bad.sum()),
            "failing_valid_elements": int(bad[mask.bool()].sum()),
            "total_elements": actual.numel(),
            "max_error_over_tolerance": float((diff / threshold).max()),
            "first_failures": entries,
        }

    base = run_all()
    repeated = run_all()
    report = {
        "purpose": "Compare pretrained logits with dense SVD reconstruction and factorized projections",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "base_repeat_max_abs_diff": {n: float((base[n] - repeated[n]).abs().max()) for n in cases},
        "comparisons": {},
    }
    del repeated
    handle = qg.apply_gates(model, targets)
    gated = handle.gated_modules()
    try:
        with ExitStack() as stack:
            for module in gated.values():
                stack.enter_context(module.all_open())
            factorized = run_all()
            dense_modules = {}
            for path, module in gated.items():
                dense = nn.Linear(
                    module.in_features,
                    module.out_features,
                    bias=module.bias is not None,
                    device="cuda:0",
                    dtype=torch.float32,
                )
                with torch.no_grad():
                    dense.weight.copy_(module.effective_weight())
                    if module.bias is not None:
                        dense.bias.copy_(module.bias)
                dense.requires_grad_(False)
                dense_modules[path] = dense
        try:
            for path, dense in dense_modules.items():
                qg._replace_module(model, path, dense)
            dense_logits = run_all()
        finally:
            for path, module in gated.items():
                qg._replace_module(model, path, module)
        for name, (_, mask) in cases.items():
            report["comparisons"][name] = {
                "factorized_vs_original": compare(factorized[name], base[name], mask),
                "dense_reconstruction_vs_original": compare(dense_logits[name], base[name], mask),
                "factorized_vs_dense_reconstruction": compare(
                    factorized[name], dense_logits[name], mask
                ),
            }
        report["factor_hashes_match_first_run"] = all(
            a["provenance"]["factor_sha256"] == b["provenance"]["factor_sha256"]
            for a, b in zip(
                handle.manifest["targets"], original_report["manifest"]["targets"], strict=True
            )
        )
    finally:
        handle.restore()
    report["selected_weights_restored"] = all(
        qg._digest(model.get_submodule(e["module_path"]).weight)
        == e["provenance"]["source_weight_sha256"]
        for e in handle.manifest["targets"]
    )
    Path("results/qwen-gates/numerical-isolation.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    for name, comparisons in report["comparisons"].items():
        print(
            name,
            {
                key: {
                    "maximum_error": entry["all_positions"]["max_abs_diff"],
                    "failures": entry["failing_elements"],
                    "valid_failures": entry["failing_valid_elements"],
                }
                for key, entry in comparisons.items()
            },
        )
    print(
        "base_repeat",
        report["base_repeat_max_abs_diff"],
        "same_factors",
        report["factor_hashes_match_first_run"],
        "restored",
        report["selected_weights_restored"],
    )


if __name__ == "__main__":
    main()
