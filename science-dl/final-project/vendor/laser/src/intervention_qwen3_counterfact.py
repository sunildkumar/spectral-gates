"""Qwen port of intervention_llama2_counterfact.py and get_counterfact.py.

Copyright (c) 2023 Pratyusha Sharma, Jordan T. Ash, Dipendra Misra.
See ../LICENSE. Local changes are documented in ../PROVENANCE.md.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import time
import urllib.request

import torch
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from laser.qwen3_laser import Qwen3SVD


MODEL = "Qwen/Qwen3-0.6B-Base"
DATA_URL = "https://rome.baulab.info/data/dsets/counterfact.json"
UPSTREAM = "d391375b0e49f9ed0133bed38f36570c2d1d2043"
RANKS = (0.9, 0.8, 0.6, 0.2, 0.1, 0.05, 0.01)
PROJECTIONS = ("gate_proj", "down_proj")  # Table 5 U_in/U_out, upstream Llama mapping


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def preprocess(raw):
    """Preserve upstream order, exact prompt expansion, and leading answer space."""
    result = []
    for fact_index, fact in enumerate(raw):
        rewrite = fact["requested_rewrite"]
        prompts = [rewrite["prompt"].format(rewrite["subject"])] + fact["paraphrase_prompts"]
        if len(prompts) != 3:
            raise ValueError("Upstream preprocessing expects two paraphrases")
        for variant, prompt in enumerate(prompts):
            result.append({"processed_index": len(result), "fact_index": fact_index,
                           "fact_id": fact["case_id"], "variant": variant,
                           "example_id": f"{fact['case_id']}:{variant}",
                           "question": prompt, "answer": " " + rewrite["target_true"]["str"]})
    return result


def split_manifest(raw, examples, digest):
    boundary = int(0.2 * len(examples))
    left = {x["fact_id"] for x in examples[:boundary]}
    right = {x["fact_id"] for x in examples[boundary:]}
    crossing = sorted(left & right)
    return {"data_url": DATA_URL, "sha256": digest, "facts": len(raw),
            "processed_examples": len(examples), "calibration_range": [0, boundary],
            "test_range": [boundary, len(examples)], "range_convention": "start inclusive, end exclusive",
            "ordering": "original JSON order; original prompt, paraphrase 0, paraphrase 1",
            "example_id_rule": "case_id:variant, variants 0/1/2; no shuffle or filtering",
            "ordered_fact_ids": [x["case_id"] for x in raw],
            "boundary_crossing_fact_ids": crossing,
            "boundary_examples": examples[max(0, boundary - 3):boundary + 3]}


def matches(text, answer):
    return answer.strip().lower() in text.strip().lower()


def answer_tokens(tokenizer, question, answer):
    """Preserve the exact generation prefix, including for boundary BPE merges."""
    prompt = tokenizer.encode(question, add_special_tokens=False)
    joint = tokenizer.encode(question + answer, add_special_tokens=False)
    if joint[:len(prompt)] == prompt and len(joint) > len(prompt):
        target, mode = joint[len(prompt):], "joint-prefix"
    else:
        target, mode = tokenizer.encode(answer, add_special_tokens=False), "separate-continuation"
    if not prompt or not target:
        raise ValueError("Empty prompt or target tokens")
    decoded = tokenizer.decode(prompt + target, clean_up_tokenization_spaces=False)
    if decoded != question + answer:
        raise ValueError("Token boundary fallback failed exact text round trip")
    return prompt, target, mode


def answer_nll(logits, ids, prompt_length):
    # Logit at prompt_length - 1 predicts the first answer token.
    return torch.nn.functional.cross_entropy(
        logits[0, prompt_length - 1:-1].float(), ids[0, prompt_length:], reduction="sum")


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def padded_inputs(sequences, pad_id, device, *, left):
    """Left padding for decoder generation; right padding for answer loss."""
    width = max(map(len, sequences))
    ids, masks = [], []
    for sequence in sequences:
        padding = width - len(sequence)
        ids.append(([pad_id] * padding + sequence) if left else (sequence + [pad_id] * padding))
        masks.append(([0] * padding + [1] * len(sequence)) if left else ([1] * len(sequence) + [0] * padding))
    return torch.tensor(ids, device=device), torch.tensor(masks, device=device)


@torch.inference_mode()
def evaluate(model, tokenizer, examples, output, batch_size=1):
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    device = next(model.parameters()).device
    config = GenerationConfig(do_sample=False, max_new_tokens=10, min_new_tokens=1,
                              eos_token_id=tokenizer.eos_token_id,
                              pad_token_id=tokenizer.eos_token_id, use_cache=True)
    synchronize(device)
    started = time.perf_counter()
    rows = []
    with Path(output).open("w") as stream:
        for start in range(0, len(examples), batch_size):
            batch = examples[start:start + batch_size]
            encoded = [answer_tokens(tokenizer, ex["question"], ex["answer"]) for ex in batch]
            inputs, mask = padded_inputs([p for p, _, _ in encoded], tokenizer.eos_token_id,
                                         device, left=True)
            generated = model.generate(input_ids=inputs, attention_mask=mask,
                                       generation_config=config)
            continuations = generated[:, inputs.shape[1]:].tolist()
            joint, joint_mask = padded_inputs([p + t for p, t, _ in encoded],
                                              tokenizer.eos_token_id, device, left=False)
            # This full-sequence loss pass never consumes a generation KV cache.
            logits = model(joint, attention_mask=joint_mask, use_cache=False).logits
            # Keep the existing per-example CE kernels/reductions, but collect
            # their scalars in one device-to-host transfer instead of one per row.
            losses = []
            for index, (prompt, target, _) in enumerate(encoded):
                length = len(prompt) + len(target)
                losses.append(answer_nll(logits[index:index + 1, :length],
                                         joint[index:index + 1, :length], len(prompt)))
            nlls = torch.stack(losses).tolist()
            # Release the vocabulary-sized output before the next model call.
            del logits, losses
            for example, (prompt, target, mode), continuation, nll in zip(batch, encoded, continuations, nlls):
                # Finished rows receive padding until the longest generation ends.
                # Count only tokens through the row's first EOS, matching batch size 1.
                if tokenizer.eos_token_id in continuation:
                    continuation = continuation[:continuation.index(tokenizer.eos_token_id) + 1]
                completion = tokenizer.decode(continuation, skip_special_tokens=True,
                                              clean_up_tokenization_spaces=False)
                full_text = tokenizer.decode(prompt + continuation, skip_special_tokens=True,
                                             clean_up_tokenization_spaces=False)
                row = dict(example, completion=completion,
                           correct=matches(completion, example["answer"]),
                           prompt_plus_completion_correct=matches(full_text, example["answer"]),
                           answer_nll=nll, answer_tokens=len(target),
                           answer_mean_nll=nll / len(target), boundary_encoding=mode,
                           generated_tokens=len(continuation))
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                rows.append(row)
    synchronize(device)
    n = len(rows)
    return {"examples": n, "accuracy": sum(x["correct"] for x in rows) / n,
            "prompt_plus_completion_accuracy_diagnostic":
                sum(x["prompt_plus_completion_correct"] for x in rows) / n,
            "answer_cross_entropy_token_mean": sum(x["answer_nll"] for x in rows)
                / sum(x["answer_tokens"] for x in rows),
            "answer_cross_entropy_example_mean": sum(x["answer_mean_nll"] for x in rows) / n,
            "multi_token_answers": sum(x["answer_tokens"] > 1 for x in rows),
            "boundary_fallbacks": sum(x["boundary_encoding"] != "joint-prefix" for x in rows),
            "generated_tokens": sum(x["generated_tokens"] for x in rows),
            "seconds": time.perf_counter() - started}


def fingerprints(model):
    return {name: hashlib.sha256(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            for name, p in model.named_parameters()}


def load_data(path):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".download")
        with urllib.request.urlopen(DATA_URL, timeout=120) as response:
            temporary.write_bytes(response.read())
        json.loads(temporary.read_bytes())  # Do not publish an invalid download.
        temporary.replace(path)
    contents = path.read_bytes()
    raw = json.loads(contents)
    examples = preprocess(raw)
    return examples, split_manifest(raw, examples, hashlib.sha256(contents).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "sweep", "test"])
    parser.add_argument("--data", type=Path, required=True, help="Untracked raw CounterFact JSON cache")
    parser.add_argument("--output", type=Path, required=True, help="New result directory; never overwritten")
    parser.add_argument("--revision", help="Immutable HF model/tokenizer commit; resolved once if omitted")
    parser.add_argument("--smoke-examples", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--selection", type=Path, help="sweep/selection.json, required for test mode")
    args = parser.parse_args()
    if args.smoke_examples < 1:
        parser.error("Smoke example count must be positive")
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    if args.mode == "test" and not args.selection:
        parser.error("Test mode requires --selection from a completed sweep")
    if args.mode != "test" and args.selection:
        parser.error("--selection is only valid in test mode")
    selection = json.loads(args.selection.read_text()) if args.selection else None
    if selection is not None and selection.get("full_calibration") is False:
        parser.error("Test mode requires a full calibration selection; partial/smoke selections are not eligible")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        parser.error("Set CUDA_VISIBLE_DEVICES=0 to use only the authorized first physical GPU")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        parser.error("Exactly one visible CUDA GPU is required")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(0)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=False)
    examples, manifest = load_data(args.data)
    boundary = manifest["calibration_range"][1]
    if selection and selection["data_sha256"] != manifest["sha256"]:
        raise ValueError("Test data does not match sweep dataset digest")
    if selection and args.revision and args.revision != selection["revision"]:
        raise ValueError("Test revision must equal sweep revision")
    revision = (selection["revision"] if selection else args.revision) or HfApi().model_info(MODEL).sha
    # Resolve named refs to their immutable commit for both model and tokenizer.
    revision = HfApi().model_info(MODEL, revision=revision).sha
    write_json(args.output / "split.json", manifest)
    config = {"mode": args.mode, "model": MODEL, "revision": revision,
              "tokenizer_revision": revision, "upstream_commit": UPSTREAM,
              "seed": 0, "dtype": "float32", "svd_dtype": "float32",
              "svd": "torch.linalg.svd, full_matrices=False; reused across ranks",
              "cuda_svd_driver": "gesvd",
              "tf32": False, "deterministic_algorithms": True,
              "cuda_allocator_config": os.environ["PYTORCH_CUDA_ALLOC_CONF"],
              "physical_gpu": 0, "device": torch.cuda.get_device_name(0),
              "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
              "driver_version": subprocess.check_output(
                  ["nvidia-smi", "--id=0", "--query-gpu=driver_version", "--format=csv,noheader"],
                  text=True).strip(),
              "python": platform.python_version(), "cuda_runtime": torch.version.cuda,
              "software": {p: importlib.metadata.version(p) for p in
                           ("torch", "transformers", "tokenizers", "huggingface-hub", "numpy")},
              "ranks": RANKS, "projections": PROJECTIONS,
              "generation": {"do_sample": False, "max_new_tokens": 10, "min_new_tokens": 1},
              "selection_rule": "max completion accuracy; min token-mean answer CE; stable candidate order",
              "data_sha256": manifest["sha256"], "smoke_examples": args.smoke_examples,
              "batch_size": args.batch_size,
              "test_evaluated": args.mode == "test"}
    write_json(args.output / "config.json", config)
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=revision, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=revision, dtype=torch.float32,
                                               attn_implementation="eager").to("cuda:0")
    model.eval().requires_grad_(False)
    config.update(num_hidden_layers=model.config.num_hidden_layers,
                  hidden_size=model.config.hidden_size,
                  intermediate_size=model.config.intermediate_size)
    write_json(args.output / "config.json", config)
    synchronize(torch.device("cuda:0"))
    load_seconds = time.perf_counter() - started
    original_hashes = fingerprints(model)
    chosen_examples = examples[boundary:] if args.mode == "test" else examples[:boundary]
    if args.mode == "smoke":
        chosen_examples = chosen_examples[:args.smoke_examples]
    # All tokenization is preflighted before evaluating any candidate, with no filtering.
    for ex in chosen_examples:
        answer_tokens(tokenizer, ex["question"], ex["answer"])
    # Warm up without scoring or consuming any test examples during smoke/sweep.
    with torch.inference_mode():
        model(torch.tensor([[tokenizer.eos_token_id]], device="cuda:0"))
    torch.cuda.reset_peak_memory_stats()
    baseline = evaluate(model, tokenizer, chosen_examples, args.output / "baseline.jsonl", args.batch_size)
    print(json.dumps({"baseline": baseline}), flush=True)
    results, checks = [], []
    if args.mode == "test":
        candidates = [] if selection["selected"]["kind"] == "baseline" else [selection["selected"]]
    elif args.mode == "smoke":
        candidates = [{"layer": model.config.num_hidden_layers - 1, "projection": "gate_proj", "fraction": 0.01}]
    else:
        candidates = [{"layer": layer, "projection": projection, "fraction": fraction}
                      for layer in range(model.config.num_hidden_layers)
                      for projection in PROJECTIONS for fraction in RANKS]
    adapter, current = None, None
    for candidate in candidates:
        key = (candidate["layer"], candidate["projection"])
        if key != current:
            del adapter
            adapter = Qwen3SVD(model, *key)
            checks.append({"matrix": adapter.name, "reconstruction_relative_error": adapter.relative_error,
                           "svd_seconds": adapter.seconds, "driver": adapter.driver,
                           "shape": list(adapter.original.shape)})
            current = key
        label = f"layer{key[0]}-{key[1]}-rho{candidate['fraction']}"
        synchronize(torch.device("cuda:0"))
        started = time.perf_counter()
        with adapter.candidate(candidate["fraction"]) as rank:
            synchronize(torch.device("cuda:0"))
            edit_seconds = time.perf_counter() - started
            integrity_started = time.perf_counter()
            changed = [name for name, digest in fingerprints(model).items() if digest != original_hashes[name]]
            if changed != [adapter.name]:
                raise RuntimeError(f"Expected exactly one changed matrix: {changed}")
            integrity_seconds = time.perf_counter() - integrity_started
            metrics = evaluate(model, tokenizer, chosen_examples, args.output / f"{label}.jsonl", args.batch_size)
        integrity_started = time.perf_counter()
        if fingerprints(model) != original_hashes:
            raise RuntimeError("Model not exactly restored after candidate")
        integrity_seconds += time.perf_counter() - integrity_started
        result = dict(candidate, kind="intervention", retained_rank=rank, metrics=metrics,
                      edit_seconds=edit_seconds, integrity_seconds=integrity_seconds, matrix=adapter.name)
        results.append(result)
        write_json(args.output / "candidates.json", results)
        write_json(args.output / "checks.json", checks)
        print(json.dumps(result), flush=True)
    all_results = [{"kind": "baseline", "metrics": baseline}] + results
    selected = min(all_results, key=lambda x: (-x["metrics"]["accuracy"],
                                              x["metrics"]["answer_cross_entropy_token_mean"]))
    summary = {"baseline": baseline, "candidates": results, "checks": checks,
               "model_load_seconds": load_seconds,
               "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
               "restoration_exact": fingerprints(model) == original_hashes,
               "all_parameters_frozen": all(not p.requires_grad for p in model.parameters()),
               "test_evaluated": args.mode == "test"}
    if args.mode == "smoke":
        count = model.config.num_hidden_layers * len(PROJECTIONS) * len(RANKS)
        ratio = boundary / len(chosen_examples)
        summary["sweep_estimate"] = {
            "candidates": count, "calibration_examples": boundary,
            "evaluation_hours": (baseline["seconds"] + count * results[0]["metrics"]["seconds"]) * ratio / 3600,
            "svd_hours": model.config.num_hidden_layers * len(PROJECTIONS) * checks[0]["svd_seconds"] / 3600,
            "editing_and_integrity_hours": count * (results[0]["edit_seconds"] + results[0]["integrity_seconds"]) / 3600,
            "caveat": "Linear extrapolation from first calibration examples and one late-layer intervention; not a budget guarantee. Excludes startup, preflight, summary IO, and final test."}
    if args.mode == "sweep":
        write_json(args.output / "selection.json", {"revision": revision,
                   "data_sha256": manifest["sha256"], "selected": selected})
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
