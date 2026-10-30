"""Fixture tests for ticket 007: split manifests and answer-only batches.

No model weights, GPU, or dataset downloads: tokenizers are fakes and the
CounterFact JSON is synthesized.
"""

import copy
import hashlib
import json
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor/laser/src"))
sys.path.insert(0, str(ROOT))
from intervention_qwen3_counterfact import answer_tokens

import gate_data


def make_raw(n_facts):
    raw = []
    for i in range(n_facts):
        raw.append(
            {
                "case_id": f"fact-{i:04d}",
                "requested_rewrite": {
                    "prompt": "Question {}?",
                    "subject": str(i),
                    "target_true": {"str": f"answer{i}"},
                },
                "paraphrase_prompts": [f"Paraphrase {i}a?", f"Paraphrase {i}b?"],
            }
        )
    return raw


def make_examples(n_facts):
    raw = make_raw(n_facts)
    digest = hashlib.sha256(json.dumps(raw).encode()).hexdigest()
    return raw, digest, gate_data.build_manifest(raw, digest)


class CharacterTokenizer:
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids, **kwargs):
        return "".join(chr(i) for i in ids if not (kwargs.get("skip_special_tokens") and i == 0))


class BoundaryTokenizer(CharacterTokenizer):
    """Joint encoding merges the prompt/answer boundary differently."""

    def encode(self, text, add_special_tokens=False):
        if text == "q answer":
            return [1000]
        return super().encode(text)


class SplitManifestChecks(unittest.TestCase):
    def test_at_most_one_fact_crosses_the_contiguous_boundary(self):
        # With three consecutive examples per fact, a single contiguous
        # boundary straddles at most one fact; that fact is excluded.
        raw, digest, manifest = make_examples(12)
        boundary = manifest["baseline_split"]["calibration_range"][1]
        crossing = manifest["baseline_split"]["boundary_crossing_fact_ids"]
        self.assertEqual(len(crossing), 1)
        self.assertEqual(manifest["assignments"][crossing[0]], gate_data.EXCLUDED_CROSSING)
        self.assertEqual(boundary, 7)  # int(0.2 * 36)
        # Only facts entirely before the boundary are eligible.
        eligible_facts = {"fact-0000", "fact-0001"}
        used = {
            e.rsplit(":", 1)[0] for part in manifest["partition_example_ids"].values() for e in part
        }
        self.assertEqual(used, eligible_facts)
        gate_data.validate_manifest(raw, digest, manifest)

    def test_grouping_and_80_20_assignment_with_deterministic_rounding(self):
        _raw, _digest, manifest = make_examples(50)
        assignments = manifest["assignments"]
        eligible = [
            f for f, a in assignments.items() if a in (gate_data.FITTING, gate_data.VALIDATION)
        ]
        n_fitting = int(0.8 * len(eligible))
        self.assertEqual(sum(a == gate_data.FITTING for a in assignments.values()), n_fitting)
        self.assertEqual(
            sum(a == gate_data.VALIDATION for a in assignments.values()), len(eligible) - n_fitting
        )
        # All variants of a fact share its assignment.
        for part in manifest["partition_example_ids"].values():
            facts = {e.rsplit(":", 1)[0] for e in part}
            self.assertTrue(all(e.rsplit(":", 1)[0] in facts for e in part))
        # Every example of an eligible fact lands in that fact's partition.
        by_fact = {}
        for name, part in manifest["partition_example_ids"].items():
            for example_id in part:
                by_fact.setdefault(example_id.rsplit(":", 1)[0], set()).add(name)
        self.assertTrue(all(len(names) == 1 for names in by_fact.values()))

    def test_reproducible_and_independent_of_other_seeds(self):
        raw, digest, manifest = make_examples(50)
        again = gate_data.build_manifest(raw, digest)
        self.assertEqual(json.dumps(manifest, sort_keys=True), json.dumps(again, sort_keys=True))
        # The split seed is namespaced; no training/shuffle seed argument exists.
        self.assertEqual(manifest["split_settings"]["split_seed"], 7)
        with self.assertRaises(TypeError):
            gate_data.build_manifest(raw, digest, training_seed=0)

    def test_save_load_and_tamper_rejection(self):
        raw, digest, manifest = make_examples(20)
        with self.temp_manifest(manifest) as path:
            loaded = gate_data.load_manifest(path)
        self.assertEqual(loaded, manifest)
        tampered = copy.deepcopy(manifest)
        victim = next(f for f, a in tampered["assignments"].items() if a == gate_data.VALIDATION)
        tampered["assignments"][victim] = gate_data.FITTING
        with self.temp_manifest(tampered) as path, self.assertRaises(ValueError):
            gate_data.load_manifest_and_validate(path, raw, digest)

    def test_test_facts_cannot_be_assigned_to_fitting(self):
        raw, digest, manifest = make_examples(20)
        boundary = manifest["baseline_split"]["calibration_range"][1]
        examples = gate_data.preprocess(raw)
        test_facts = {x["fact_id"] for x in examples[boundary:]}
        used = {
            f
            for f, a in manifest["assignments"].items()
            if a in (gate_data.FITTING, gate_data.VALIDATION)
        }
        self.assertFalse(used & test_facts)
        # Directly corrupting the assignment is detected on validation.
        manifest["assignments"][min(test_facts)] = gate_data.FITTING
        with self.assertRaises(ValueError):
            gate_data.validate_manifest(raw, digest, manifest)

    def test_diagnostics_subset_is_fixed_and_from_fitting(self):
        _raw, _digest, manifest = make_examples(50)
        ids = manifest["diagnostics_example_ids"]
        self.assertEqual(len(ids), 24)
        self.assertEqual(ids, manifest["partition_example_ids"]["fitting"][:24])

    def test_revision_recorded(self):
        _, _, manifest = make_examples(5)
        self.assertEqual(manifest["model"]["revision"], gate_data.MODEL_REVISION)

    def test_changed_text_rejected_even_with_stale_digest(self):
        raw, digest, manifest = make_examples(50)
        raw[0]["requested_rewrite"]["target_true"]["str"] = "different answer"
        with self.assertRaises(ValueError):
            gate_data.validate_manifest(raw, digest, manifest)

    def test_provenance_and_baseline_tampering_rejected(self):
        raw, digest, manifest = make_examples(50)
        for section, field, value in [
            ("dataset", "sha256", "0" * 64),
            ("baseline_split", "calibration_range", [0, 1]),
            ("preprocessing", "source_sha256", "0" * 64),
            ("model", "tokenizer_revision", "0" * 40),
        ]:
            with self.subTest(field=field):
                changed = copy.deepcopy(manifest)
                changed[section][field] = value
                with self.assertRaises(ValueError):
                    gate_data.validate_manifest(raw, digest, changed)

    def test_provenance_ignores_unrelated_evaluator_edits(self):
        from unittest.mock import patch

        source = (gate_data._VENDOR_SRC / "intervention_qwen3_counterfact.py").read_text()
        changed = source.replace('reduction="sum"', 'reduction="mean"')
        self.assertNotEqual(source, changed)
        self.assertEqual(
            gate_data.preprocessing_source_digest(source),
            gate_data.preprocessing_source_digest(changed),
        )
        self.assertEqual(
            gate_data.preprocessing_source_digest(source),
            gate_data.preprocessing_source_digest("# unrelated comment\n" + source),
        )
        raw, digest, manifest = make_examples(50)
        with patch.object(Path, "read_text", return_value=changed):
            gate_data.validate_manifest(raw, digest, manifest)

    def test_provenance_rejects_preprocessing_and_split_edits(self):
        from unittest.mock import patch

        source = (gate_data._VENDOR_SRC / "intervention_qwen3_counterfact.py").read_text()
        raw, digest, manifest = make_examples(50)
        for changed in (
            source.replace('" " + rewrite', '"  " + rewrite'),
            source.replace("int(0.2 * len(examples))", "int(0.3 * len(examples))"),
        ):
            self.assertNotEqual(source, changed)
            with (
                patch.object(Path, "read_text", return_value=changed),
                self.assertRaises(ValueError),
            ):
                gate_data.validate_manifest(raw, digest, manifest)

    def test_integer_fact_ids_survive_json_roundtrip(self):
        raw = make_raw(50)
        for i, fact in enumerate(raw):
            fact["case_id"] = i
        digest = gate_data.canonical_dataset_digest(raw)
        manifest = gate_data.build_manifest(raw, digest)
        with self.temp_manifest(manifest) as path:
            self.assertEqual(gate_data.load_manifest_and_validate(path, raw, digest), manifest)
        self.assertEqual(len(manifest["assignments"]), 50)
        self.assertTrue(all(isinstance(k, str) for k in manifest["assignments"]))

    def test_aligned_boundary_has_no_crossing_and_duplicates_rejected(self):
        _, _, manifest = make_examples(10)
        self.assertEqual(manifest["baseline_split"]["boundary_crossing_fact_ids"], [])
        raw = make_raw(10)
        raw[1]["case_id"] = raw[0]["case_id"]
        with self.assertRaises(ValueError):
            gate_data.build_manifest(raw, gate_data.canonical_dataset_digest(raw))

    def test_named_partition_loading_checks_real_file_bytes(self):
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "data.json"
            path = Path(directory) / "manifest.json"
            data.write_text(json.dumps(make_raw(50)))
            raw, digest = gate_data.read_dataset(data)
            manifest = gate_data.build_manifest(raw, digest)
            gate_data.save_manifest(manifest, path)
            for partition in ("fitting", "validation", "diagnostics", "test"):
                examples = gate_data.load_partition(path, data, partition)
                ids = [x["example_id"] for x in examples]
                if partition == "test":
                    self.assertEqual(len(ids), 120)
                else:
                    expected = (
                        manifest["diagnostics_example_ids"]
                        if partition == "diagnostics"
                        else manifest["partition_example_ids"][partition]
                    )
                    self.assertEqual(ids, expected)
            data.write_text(json.dumps(raw) + " ")
            with self.assertRaises(ValueError):
                gate_data.load_partition(path, data, "fitting")

    @staticmethod
    def temp_manifest(manifest):
        import tempfile

        class _Tmp:
            def __enter__(self):
                self.dir = tempfile.TemporaryDirectory()
                self.path = Path(self.dir.name) / "manifest.json"
                gate_data.save_manifest(manifest, self.path)
                return self.path

            def __exit__(self, *args):
                self.dir.cleanup()

        return _Tmp()


class AnswerOnlyCollatorChecks(unittest.TestCase):
    def setUp(self):
        self.collator = gate_data.AnswerOnlyCollator(CharacterTokenizer())

    def examples(self, tokenizer=None):
        collator = gate_data.AnswerOnlyCollator(tokenizer or CharacterTokenizer())
        return collator, [
            {"example_id": "f0:0", "question": "qq", "answer": " a"},
            {"example_id": "f1:0", "question": "longer q", "answer": " bb"},
            {"example_id": "f2:0", "question": "q", "answer": " ccc"},
        ]

    def test_masks_prompt_and_padding_by_position(self):
        collator, examples = self.examples()
        batch = collator(examples)
        width = batch["input_ids"].shape[1]
        for row, prompt_length, answer_length in zip(
            range(3), batch["prompt_lengths"], batch["answer_lengths"]
        ):
            total = prompt_length + answer_length
            # Padding may equal EOS, so masking is by position/attention mask.
            self.assertTrue(torch.all(batch["attention_mask"][row, total:] == 0))
            self.assertTrue(torch.all(batch["labels"][row, :prompt_length] == -100))
            self.assertTrue(torch.all(batch["labels"][row, total:] == -100))
            kept = batch["labels"][row, prompt_length:total]
            self.assertTrue(torch.all(kept != -100))
            self.assertEqual(len(kept), answer_length)
            self.assertEqual((batch["attention_mask"][row] == 1).sum().item(), total)
        self.assertEqual(
            width, max(p + a for p, a in zip(batch["prompt_lengths"], batch["answer_lengths"]))
        )

    def test_model_inputs_excludes_metadata(self):
        collator, examples = self.examples()
        model_inputs = gate_data.AnswerOnlyCollator.model_inputs(collator(examples))
        self.assertEqual(sorted(model_inputs), ["attention_mask", "input_ids", "labels"])
        self.assertEqual(model_inputs["input_ids"].shape[0], 3)

    def test_batched_loss_agrees_with_direct_answer_tokens(self):
        torch.manual_seed(3)
        vocab, hidden = 130, 8
        model = torch.nn.Linear(hidden, vocab, bias=False)
        collator, examples = self.examples()
        batch = collator(examples)
        logits = model(torch.randn(3, batch["input_ids"].shape[1], hidden))
        result = gate_data.answer_loss(logits, batch)
        for index, example in enumerate(examples):
            prompt, target, _ = answer_tokens(
                CharacterTokenizer(), example["question"], example["answer"]
            )
            full = prompt + target
            direct = gate_data.answer_nll(
                logits[index : index + 1, : len(full)].detach(), torch.tensor([full]), len(prompt)
            )
            self.assertAlmostEqual(result["per_example_sum"][index].item(), direct.item(), places=6)
        # Token- and example-weighted reductions match the evaluator semantics.
        token_mean = (result["per_example_sum"].sum() / result["answer_lengths"].sum()).item()
        example_mean = (result["per_example_sum"] / result["answer_lengths"]).mean().item()
        self.assertGreater(token_mean, 0)
        self.assertNotAlmostEqual(token_mean, example_mean)  # unequal answer lengths

    def test_low_precision_loss_avoids_full_context_cast_and_preserves_gradients(self):
        from unittest.mock import patch

        collator, examples = self.examples()
        examples[0]["question"] = "q" * 64
        batch = collator(examples)
        shared_nll = gate_data.answer_nll
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                logits = torch.randn(
                    3, batch["input_ids"].shape[1], 130, dtype=dtype, requires_grad=True
                )

                def checked_nll(
                    view, ids, prompt_length, expected_dtype=dtype, source_logits=logits
                ):
                    self.assertEqual(view.dtype, expected_dtype)
                    self.assertEqual(
                        view.untyped_storage().data_ptr(),
                        source_logits.untyped_storage().data_ptr(),
                    )
                    return shared_nll(view, ids, prompt_length)

                with patch.object(gate_data, "answer_nll", side_effect=checked_nll) as checked:
                    actual = gate_data.answer_loss(logits, batch)["per_example_sum"]
                self.assertEqual(checked.call_count, len(examples))
                # Independent, shifted masked-CE reference. Full-context conversion
                # is intentionally limited to this small CPU fixture.
                expected = (
                    torch.nn.functional.cross_entropy(
                        logits[:, :-1].float().reshape(-1, 130),
                        batch["labels"][:, 1:].reshape(-1),
                        reduction="none",
                    )
                    .reshape(3, -1)
                    .sum(1)
                )
                self.assertEqual(actual.dtype, torch.float32)
                torch.testing.assert_close(actual, expected)
                actual_grad = torch.autograd.grad(actual.sum(), logits, retain_graph=True)[0]
                expected_grad = torch.autograd.grad(expected.sum(), logits)[0]
                torch.testing.assert_close(actual_grad, expected_grad)

    def test_causal_shift_first_label_predicted_from_last_prompt_position(self):
        collator, examples = self.examples()
        batch = collator(examples[:1])
        prompt_length = batch["prompt_lengths"][0]
        # Labels are unshifted; the model shifts internally exactly once.
        self.assertEqual(batch["labels"][0, prompt_length - 1].item(), -100)
        self.assertEqual(
            batch["input_ids"][0, prompt_length].item(), batch["labels"][0, prompt_length].item()
        )
        logits = torch.randn(1, batch["input_ids"].shape[1], 130, requires_grad=True)
        shifted = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, 130), batch["labels"][:, 1:].reshape(-1), reduction="sum"
        )
        actual = gate_data.answer_loss(logits, batch)["per_example_sum"].sum()
        torch.testing.assert_close(actual, shifted)
        actual.backward()
        self.assertGreater(logits.grad[0, prompt_length - 1].abs().sum().item(), 0)
        self.assertEqual(logits.grad[0, -1].abs().sum().item(), 0)

    def test_boundary_fallback_matches_shared_tokenizer_code(self):
        collator, _examples = self.examples(BoundaryTokenizer())
        batch = collator([{"example_id": "x:0", "question": "q", "answer": " answer"}])
        # BoundaryTokenizer encodes "q answer" jointly as one merged token.
        _prompt, target, mode = answer_tokens(BoundaryTokenizer(), "q", " answer")
        self.assertEqual(mode, "separate-continuation")
        self.assertEqual(batch["answer_lengths"][0], len(target))
        self.assertEqual(batch["labels"][0, batch["prompt_lengths"][0]].item(), target[0])

    def test_context_limit_rejects_instead_of_truncating(self):
        collator = gate_data.AnswerOnlyCollator(CharacterTokenizer(), max_length=6)
        with self.assertRaises(ValueError):
            collator([{"example_id": "x:0", "question": "qqqqq", "answer": " aaa"}])
        batch = collator([{"example_id": "x:0", "question": "qqq", "answer": " aa"}])
        self.assertEqual(batch["input_ids"].shape[1], 6)

    def test_eos_answer_is_not_masked_as_padding(self):
        batch = self.collator(
            [
                {"example_id": "a", "question": "q", "answer": " \x00"},
                {"example_id": "b", "question": "long prompt", "answer": " answer"},
            ]
        )
        self.assertEqual(batch["labels"][0, 2].item(), 0)
        self.assertEqual(batch["attention_mask"][0, 2].item(), 1)
        self.assertTrue(torch.all(batch["labels"][0, 3:] == -100))

    def test_unequal_length_shifted_loss_and_gradients(self):
        collator, examples = self.examples()
        batch = collator(examples)
        logits = torch.randn(3, batch["input_ids"].shape[1], 130, requires_grad=True)
        result = gate_data.answer_loss(logits, batch)
        shifted = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, 130), batch["labels"][:, 1:].reshape(-1), reduction="none"
        ).reshape(3, -1)
        torch.testing.assert_close(result["per_example_sum"], shifted.sum(dim=1))
        torch.testing.assert_close(
            result["per_example_sum"].sum() / result["answer_lengths"].sum(),
            shifted.sum() / batch["labels"][:, 1:].ne(-100).sum(),
        )
        grad = torch.autograd.grad(result["per_example_sum"].sum(), logits, retain_graph=True)[0]
        direct_grad = torch.autograd.grad(shifted.sum(), logits)[0]
        torch.testing.assert_close(grad, direct_grad)

    def test_tokenization_metadata_and_invalid_settings(self):
        metadata = self.collator.tokenization_metadata()
        self.assertEqual(metadata["tokenizer_revision"], gate_data.MODEL_REVISION)
        self.assertEqual(metadata["max_length"], 2048)
        for length in (None, 0, 1):
            with self.assertRaises(ValueError):
                gate_data.AnswerOnlyCollator(CharacterTokenizer(), max_length=length)
        with self.assertRaises(ValueError):
            gate_data.AnswerOnlyCollator(CharacterTokenizer(), revision="main")
        with self.assertRaises(ValueError):
            self.collator([])

    def test_empty_or_answerless_inputs_rejected(self):
        with self.assertRaises(ValueError):
            self.collator([{"example_id": "x:0", "question": "", "answer": " a"}])

    def test_verified_larger_tokenizer_identity_preserves_encodings(self):
        tokenizer = CharacterTokenizer()
        rows = [{"example_id": "fixture", "question": "q", "answer": " answer"}]
        before = gate_data.AnswerOnlyCollator(tokenizer)(rows)
        tokenizer._nyu_model_identity = {"name": "Qwen/Qwen3-1.7B-Base", "revision": "a" * 40}
        collator = gate_data.AnswerOnlyCollator(tokenizer)
        after = collator(rows)
        for key in ("input_ids", "attention_mask", "labels"):
            torch.testing.assert_close(before[key], after[key], rtol=0, atol=0)
        self.assertEqual(
            collator.tokenization_metadata()["model"], tokenizer._nyu_model_identity["name"]
        )
        self.assertEqual(collator.tokenization_metadata()["tokenizer_revision"], "a" * 40)
        with self.assertRaises(ValueError):
            gate_data.AnswerOnlyCollator(tokenizer, revision=gate_data.MODEL_REVISION)


if __name__ == "__main__":
    unittest.main()
