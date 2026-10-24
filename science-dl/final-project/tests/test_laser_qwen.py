"""CPU checks for the Qwen LASER port; no downloads or model checkpoint needed."""

import hashlib
import io
import json
import pickle
import runpy
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor/laser/src"))
import intervention_qwen3_counterfact as runner
from intervention_qwen3_counterfact import (
    answer_nll,
    answer_tokens,
    evaluate,
    matches,
    padded_inputs,
    preprocess,
    split_manifest,
)
from laser.qwen3_laser import Qwen3SVD


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(num_hidden_layers=2)
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList()
        for _ in range(2):
            layer = torch.nn.Module()
            layer.mlp = torch.nn.Module()
            layer.mlp.gate_proj = torch.nn.Linear(4, 7, bias=False)
            layer.mlp.up_proj = torch.nn.Linear(4, 7, bias=False)
            layer.mlp.down_proj = torch.nn.Linear(7, 4, bias=False)
            self.model.layers.append(layer)
        self.requires_grad_(False)


class CharacterTokenizer:
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids, **kwargs):
        return "".join(chr(i) for i in ids if not (kwargs.get("skip_special_tokens") and i == 0))


class BoundaryTokenizer(CharacterTokenizer):
    def encode(self, text, add_special_tokens=False):
        return [1000] if text == "q answer" else super().encode(text, add_special_tokens)


class LaserChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_preprocessing_and_literal_split(self):
        raw = [
            {
                "case_id": 100 + i,
                "requested_rewrite": {
                    "subject": f"S{i}",
                    "prompt": "{} speaks",
                    "target_true": {"str": "French"},
                    "target_new": {"str": "WRONG"},
                },
                "paraphrase_prompts": [f"P{i}a", f"P{i}b"],
            }
            for i in range(6)
        ]
        examples = preprocess(raw)
        self.assertEqual([x["question"] for x in examples[:3]], ["S0 speaks", "P0a", "P0b"])
        self.assertTrue(all(x["answer"] == " French" for x in examples))
        # Execute the unmodified upstream preprocessing offline and compare every pair.
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "upstream.p"
            with (
                patch.object(sys, "argv", ["get_counterfact.py", "--path", str(destination)]),
                patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(raw).encode())),
            ):
                runpy.run_path(
                    str(ROOT / "vendor/laser/scripts/get_counterfact.py"), run_name="__main__"
                )
            upstream = pickle.loads(destination.read_bytes())
        self.assertEqual(
            upstream, [{"question": x["question"], "gold-answer": x["answer"]} for x in examples]
        )
        split = split_manifest(raw, examples, "digest")
        self.assertEqual(split["calibration_range"], [0, 3])
        self.assertEqual(split["test_range"], [3, 18])
        self.assertEqual(split["boundary_crossing_fact_ids"], [])
        # Seven facts -> 21 prompts, cutoff 4: fact 101 deliberately crosses.
        raw.append(dict(raw[-1], case_id=106))
        split = split_manifest(raw, preprocess(raw), "digest")
        self.assertEqual(split["calibration_range"], [0, 4])
        self.assertEqual(split["boundary_crossing_fact_ids"], [101])

    def test_completion_and_diagnostic_are_distinct(self):
        self.assertFalse(matches("Nobody knows", " Paris"))
        self.assertTrue(matches("Paris is a city Nobody knows", " Paris"))
        self.assertTrue(matches("  The answer is PARIS. ", " Paris "))

    def test_multitoken_answer_and_boundary_fallback(self):
        for tokenizer, mode in [
            (CharacterTokenizer(), "joint-prefix"),
            (BoundaryTokenizer(), "separate-continuation"),
        ]:
            prompt, answer, actual_mode = answer_tokens(tokenizer, "q", " answer")
            self.assertEqual(prompt, [ord("q")])
            self.assertEqual(len(answer), 7)
            self.assertEqual(actual_mode, mode)

    def test_causal_answer_loss_excludes_prompt_tokens(self):
        ids = torch.tensor([[0, 1, 2, 3, 4]])
        logits = torch.zeros(1, 5, 6)
        logits[0, 1, 2] = 3
        logits[0, 2, 3] = 4
        logits[0, 3, 4] = 5
        actual = answer_nll(logits, ids, 2)
        expected = sum(torch.log(torch.exp(torch.tensor(float(x))) + 5) - x for x in (3, 4, 5))
        torch.testing.assert_close(actual, expected)
        logits[0, 0] = 100  # Prompt-only logits do not change the answer loss.
        torch.testing.assert_close(answer_nll(logits, ids, 2), actual)

    def test_evaluator_primary_and_diagnostic_outputs(self):
        class ToyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

            def generate(self, input_ids, **kwargs):
                self.generation_config_used = kwargs["generation_config"]
                return torch.cat([input_ids, torch.tensor([[ord("b")]])], dim=1)

            def forward(self, ids, attention_mask=None, use_cache=None):
                self.loss_use_cache = use_cache
                return SimpleNamespace(logits=torch.zeros(1, ids.shape[1], 128))

        model = ToyModel()
        examples = [{"question": "aa", "answer": " aa", "example_id": "0:0"}]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "rows.jsonl"
            metrics = evaluate(model, CharacterTokenizer(), examples, output)
            self.assertIn('"completion": "b"', output.read_text())
        self.assertEqual(metrics["accuracy"], 0)
        self.assertEqual(metrics["prompt_plus_completion_accuracy_diagnostic"], 1)
        self.assertEqual(metrics["multi_token_answers"], 1)
        self.assertAlmostEqual(
            metrics["answer_cross_entropy_token_mean"],
            float(torch.log(torch.tensor(128.0))),
            places=5,
        )
        self.assertFalse(model.generation_config_used.do_sample)
        self.assertEqual(model.generation_config_used.max_new_tokens, 10)
        self.assertIs(model.loss_use_cache, False)
        self.assertTrue(model.generation_config_used.use_cache)

    def test_partial_selection_rejected_before_data_model_or_cuda_access(self):
        for kind in ("baseline", "intervention"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                selection = Path(directory) / "selection.json"
                selection.write_text(
                    json.dumps({"full_calibration": False, "selected": {"kind": kind}})
                )
                errors = io.StringIO()
                with (
                    patch.object(
                        sys,
                        "argv",
                        [
                            "runner",
                            "test",
                            "--data",
                            "unused",
                            "--output",
                            str(Path(directory) / "output"),
                            "--selection",
                            str(selection),
                        ],
                    ),
                    patch.object(runner, "load_data") as data,
                    patch.object(runner.AutoModelForCausalLM, "from_pretrained") as model,
                    patch.object(runner.AutoTokenizer, "from_pretrained") as tokenizer,
                    patch.object(runner.torch.cuda, "is_available") as cuda,
                    patch.object(runner, "evaluate") as evaluate_test,
                    redirect_stderr(errors),
                    self.assertRaises(SystemExit) as error,
                ):
                    runner.main()
                self.assertEqual(error.exception.code, 2)
                self.assertIn("full calibration selection", errors.getvalue())
                for unused in (data, model, tokenizer, cuda, evaluate_test):
                    unused.assert_not_called()
                self.assertFalse((Path(directory) / "output").exists())

    def test_batched_padding_masks(self):
        for left, expected_ids, expected_mask in [
            (True, [[0, 0, 7], [8, 9, 10]], [[0, 0, 1], [1, 1, 1]]),
            (False, [[7, 0, 0], [8, 9, 10]], [[1, 0, 0], [1, 1, 1]]),
        ]:
            ids, mask = padded_inputs([[7], [8, 9, 10]], 0, torch.device("cpu"), left=left)
            self.assertEqual(ids.tolist(), expected_ids)
            self.assertEqual(mask.tolist(), expected_mask)

    def test_batched_qwen_matches_single_with_variable_lengths_and_partial_batch(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM

        config = Qwen3Config(
            vocab_size=128,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=4,
            eos_token_id=0,
            pad_token_id=0,
            attention_dropout=0.0,
        )
        config._attn_implementation = "eager"
        model = Qwen3ForCausalLM(config).eval().requires_grad_(False)
        examples = [
            {"question": q, "answer": a, "example_id": str(i)}
            for i, (q, a) in enumerate([("q", " aa"), ("longer question", " b"), ("short", " ccc")])
        ]
        with tempfile.TemporaryDirectory() as directory:
            single = Path(directory) / "single.jsonl"
            batched = Path(directory) / "batched.jsonl"
            evaluate(model, CharacterTokenizer(), examples, single, batch_size=1)
            evaluate(model, CharacterTokenizer(), examples, batched, batch_size=2)
            for original, actual in zip(
                map(json.loads, single.read_text().splitlines()),
                map(json.loads, batched.read_text().splitlines()),
            ):
                for key in (
                    "completion",
                    "correct",
                    "prompt_plus_completion_correct",
                    "example_id",
                    "generated_tokens",
                    "answer_tokens",
                    "boundary_encoding",
                ):
                    self.assertEqual(original[key], actual[key], key)
                self.assertAlmostEqual(original["answer_nll"], actual["answer_nll"], places=5)

    def test_batched_eos_padding_is_excluded(self):
        class FinishedRows(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

            def generate(self, input_ids, **kwargs):
                suffixes = [[ord("b"), 0, 0], [ord("b"), ord("b"), 0]]
                return torch.cat([input_ids, torch.tensor(suffixes)], dim=1)

            def forward(self, ids, attention_mask=None, use_cache=None):
                return SimpleNamespace(logits=torch.zeros(ids.shape[0], ids.shape[1], 128))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            evaluate(
                FinishedRows(),
                CharacterTokenizer(),
                [{"question": "a", "answer": " b"}, {"question": "long", "answer": " bb"}],
                path,
                batch_size=2,
            )
            rows = list(map(json.loads, path.read_text().splitlines()))
        self.assertEqual([x["generated_tokens"] for x in rows], [2, 3])
        self.assertEqual([x["completion"] for x in rows], ["b", "bb"])

    def test_targeting_rectangular_reconstruction_and_restoration(self):
        for projection in Qwen3SVD.PROJECTIONS:
            with self.subTest(projection=projection):
                model = TinyModel()
                original = {n: p.clone() for n, p in model.named_parameters()}
                adapter = Qwen3SVD(model, 1, projection)
                self.assertLess(adapter.relative_error, 1e-5)
                with adapter.candidate(1):
                    self.assertTrue(torch.equal(adapter.parameter, adapter.original))
                with adapter.candidate(0.5) as rank:
                    self.assertEqual(rank, 2)
                    changed = [
                        n for n, p in model.named_parameters() if not torch.equal(p, original[n])
                    ]
                    self.assertEqual(changed, [f"model.layers.1.mlp.{projection}.weight"])
                    expected = (adapter.u[:, :rank] * adapter.s[:rank]) @ adapter.vh[:rank]
                    torch.testing.assert_close(adapter.parameter, expected)
                self.assertTrue(
                    all(torch.equal(p, original[n]) for n, p in model.named_parameters())
                )
                # The second candidate must derive from the original fixed decomposition.
                with adapter.candidate(0.75):
                    expected = (adapter.u[:, :3] * adapter.s[:3]) @ adapter.vh[:3]
                    torch.testing.assert_close(adapter.parameter, expected)
                self.assertTrue(all(not p.requires_grad for p in model.parameters()))

    def test_restoration_after_exception(self):
        adapter = Qwen3SVD(TinyModel(), 0, "gate_proj")
        with self.assertRaisesRegex(RuntimeError, "deliberate"), adapter.candidate(0.5):
            raise RuntimeError("deliberate")
        self.assertTrue(torch.equal(adapter.parameter, adapter.original))
        with torch.no_grad():
            adapter.parameter.add_(1)
        with self.assertRaisesRegex(RuntimeError, "original matrix"), adapter.candidate(0.5):
            pass

    def test_invalid_matrix_and_rank(self):
        with self.assertRaises(ValueError):
            Qwen3SVD(TinyModel(), 2, "gate_proj")
        with self.assertRaises(ValueError):
            Qwen3SVD(TinyModel(), 0, "q_proj")
        adapter = Qwen3SVD(TinyModel(), 0, "down_proj")
        for fraction in (0, -1, 1.1, 0.01):
            with self.assertRaises(ValueError), adapter.candidate(fraction):
                pass

    def test_vendored_original_file_hashes(self):
        root = ROOT / "vendor/laser"
        for line in (root / "UPSTREAM_FILES.sha256").read_text().splitlines():
            digest, path = line.split("  ", 1)
            self.assertEqual(hashlib.sha256((root / path).read_bytes()).hexdigest(), digest, path)


if __name__ == "__main__":
    unittest.main()
