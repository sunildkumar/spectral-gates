"""Inspect greedy token margins for fitting completions changed by FP32 roundoff.

Reconstruct the original batch and compare source, dense SVD and factorized
all-open generation at their first divergent token. Preserve token IDs, top
scores and same-prefix score differences, without changing the saved basis or
evaluating a held-out partition.
"""

import argparse
import json
import sys
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch
from full_fitting import install_configured, runtime, write_json
from prepare_all_mlp import snapshot
from transformers import GenerationConfig

import qwen_gates as qg
from gate_data import load_partition
from qwen_recovery import frozen_digest
from task_learning import MANIFEST

# gate_data exposes the same vendored tokenization used by the scorer.
# isort: split
from intervention_qwen3_counterfact import answer_tokens, padded_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    runtime()
    root = args.root / "roundoff-v1"
    output = root / ("token-margins" if args.attempt == 1 else f"token-margins-v{args.attempt}")
    output.mkdir(exist_ok=False)
    snapshot(
        output / "executed-source",
        [
            str(Path(__file__).relative_to(Path(qg.__file__).parent)),
        ],
    )
    rows = {
        name: [
            json.loads(line) for line in (root / name / "examples.jsonl").read_text().splitlines()
        ]
        for name in ("source", "dense", "factorized")
    }
    indices = [
        index
        for index, a in enumerate(rows["source"])
        if any(
            a["completion"] != rows[name][index]["completion"] for name in ("dense", "factorized")
        )
    ]
    report = json.loads((args.root / "preflight-v1/report.json").read_text())
    model, tokenizer = qg.load_pretrained()
    model.to("cuda:0").eval().requires_grad_(False)
    before = frozen_digest(model)
    handle = install_configured(
        model,
        [qg.GateTarget(**entry["target"]) for entry in report["target_manifest"]["targets"]],
        [(path, Path(source["path"])) for path, source in report["factor_sources"].items()],
    )
    modules = handle.gated_modules()
    dense = {}
    for path, module in modules.items():
        dense[path] = deepcopy(handle.originals[path])
        with torch.no_grad():
            dense[path].weight.copy_((module.U * module.s) @ module.Vh)
    examples = load_partition(MANIFEST, args.dataset, "fitting")
    config = GenerationConfig(
        do_sample=False,
        max_new_tokens=10,
        min_new_tokens=1,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
        use_cache=True,
        return_dict_in_generate=True,
        output_scores=True,
    )
    cases = []
    for index in indices:
        start = index // 16 * 16
        batch = examples[start : start + 16]
        row = index - start
        prompt_ids = [answer_tokens(tokenizer, ex["question"], ex["answer"])[0] for ex in batch]
        ids, masks = padded_inputs(
            prompt_ids, tokenizer.eos_token_id, torch.device("cuda:0"), left=True
        )
        tokens, scores = {}, {}
        try:
            with ExitStack() as stack:
                for module in modules.values():
                    stack.enter_context(module.all_open())
                for name, replacements in (
                    ("source", handle.originals),
                    ("dense", dense),
                    ("factorized", modules),
                ):
                    for path, module in replacements.items():
                        qg._replace_module(model, path, module)
                    with torch.inference_mode():
                        result = model.generate(
                            input_ids=ids, attention_mask=masks, generation_config=config
                        )
                    tokens[name] = result.sequences[row, ids.shape[1] :].tolist()
                    scores[name] = [values[row].cpu() for values in result.scores]
                    del result
        finally:
            for path, module in modules.items():
                qg._replace_module(model, path, module)
        variant = "factorized" if tokens["source"] != tokens["factorized"] else "dense"
        divergence = next(
            step for step, (a, b) in enumerate(zip(tokens["source"], tokens[variant])) if a != b
        )
        details = {}
        for name, token_ids in tokens.items():
            values, positions = scores[name][divergence].topk(5)
            details[name] = {
                "tokens": token_ids,
                "completion": tokenizer.decode(token_ids, skip_special_tokens=True),
                "top_token_ids": positions.tolist(),
                "top_scores": values.tolist(),
                "top_two_margin": float(values[0] - values[1]),
            }
        cases.append(
            {
                "example_id": examples[index]["example_id"],
                "fitting_index": index,
                "batch_start": start,
                "batch_size": len(batch),
                "first_divergent_step": divergence,
                "compared_variant": variant,
                "shared_prefix": tokens["source"][:divergence],
                "generations": details,
                "max_same_prefix_score_difference": float(
                    (scores[variant][divergence] - scores["source"][divergence]).abs().max()
                ),
                "both_incorrect": not rows["source"][index]["correct"]
                and not rows[variant][index]["correct"],
            }
        )
    handle.restore()
    write_json(
        output / "result.json",
        {
            "cases": cases,
            "source_frozen_unchanged": frozen_digest(model) == before,
        },
    )


if __name__ == "__main__":
    main()
