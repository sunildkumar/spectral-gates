"""Dispatcher/checkpoint checks without CUDA, downloads, or a model checkpoint."""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments/laser"
sys.path.insert(0, str(EXPERIMENTS))
import parallel_search as search


def manifest(jobs):
    return {
        "manifest_id": "test-run",
        "jobs": jobs,
        "calibration_examples": 2,
        "revision": "pinned",
        "data_sha256": "data",
        "full_calibration": False,
    }


def publish(root, config, identity, *, accuracy=0.5, loss=2.0, directory=None):
    name = identity["candidate_id"]
    directory = directory or root / "candidates"
    directory.mkdir(parents=True, exist_ok=True)
    rows = directory / (name + ".jsonl")
    rows.write_text('{"example_id":"0:0"}\n{"example_id":"0:1"}\n')
    record = {
        **identity,
        "kind": "baseline" if name == "baseline" else "intervention",
        "manifest_id": config["manifest_id"],
        "restoration_exact": True,
        "metrics": {
            "examples": 2,
            "accuracy": accuracy,
            "answer_cross_entropy_token_mean": loss,
            "prompt_plus_completion_accuracy_diagnostic": 1.0,
            "seconds": 0.1,
        },
        "examples_file": str(rows.relative_to(root)),
        "examples_sha256": search.digest(rows),
    }
    search.atomic_json(directory / (name + ".json"), record)
    return record


class ParallelSearchChecks(unittest.TestCase):
    def test_reverse_resume_preserves_completed_results_and_selection_order(self):
        jobs = search.matrix_jobs([0, 1, 27], ["gate_proj", "up_proj"], [0.1, 0.01])
        config = manifest(jobs)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            publish(root, config, search.expected_candidates(config)[0])
            pending = search.schedule_jobs(search.remaining_jobs(root, config), "descending")
            self.assertEqual([job["layer"] for job in pending], [27, 27, 1, 1, 0, 0])
            self.assertEqual(pending[-2]["ranks"], [0.01])
            self.assertEqual(config["jobs"], jobs)
            self.assertEqual(search.expected_candidates(config)[0]["layer"], 0)
            assigned = search.partition(pending, ["0", "1"])
            self.assertTrue(all(plan["jobs"][0]["layer"] == 27 for plan in assigned))

    def test_resume_accepts_only_known_dispatcher_upgrade(self):
        saved = {
            "manifest_id": "original-id",
            "batch_size": 128,
            "source_sha256": {
                search.DISPATCHER_PATH: search.PREVIOUS_DISPATCHER_SHA256,
                "evaluator": "unchanged",
            },
        }
        current = json.loads(json.dumps(saved))
        current["manifest_id"] = "updated-id"
        current["source_sha256"][search.DISPATCHER_PATH] = "new-dispatcher"
        self.assertEqual(search.resume_manifest(saved, current), saved)
        self.assertEqual(search.resume_manifest(current, current), current)
        for field in ("batch_size", "evaluator", "unknown_predecessor"):
            changed = json.loads(json.dumps(current))
            previous = json.loads(json.dumps(saved))
            if field == "batch_size":
                changed["batch_size"] = 32
            elif field == "evaluator":
                changed["source_sha256"]["evaluator"] = "different"
            else:
                previous["source_sha256"][search.DISPATCHER_PATH] = "unknown"
            with self.assertRaises(ValueError):
                search.resume_manifest(previous, changed)

    def test_full_grid_is_disjoint_and_keeps_all_ranks_on_one_worker(self):
        jobs = search.matrix_jobs(list(range(28)), search.PROJECTIONS, search.RANKS)
        for count in (1, 2, 5, 100):
            plans = search.partition(jobs, [str(i) for i in range(count)])
            self.assertEqual(len(plans), min(count, 84))
            assigned = [job for plan in plans for job in plan["jobs"]]
            self.assertEqual(len(assigned), 84)
            self.assertEqual(len({(j["layer"], j["projection"]) for j in assigned}), 84)
            self.assertEqual(sum(len(j["ranks"]) for j in assigned), 588)
            self.assertTrue(all(j["ranks"] == list(search.RANKS) for j in assigned))
        self.assertEqual(
            [len(p["jobs"]) for p in search.partition(jobs, list("01234"))], [17, 17, 17, 17, 16]
        )

    def test_device_masks_preserve_indices_and_uuids(self):
        self.assertEqual(search.visible_masks("2, 5,GPU-abc", 3), ["2", "5", "GPU-abc"])
        self.assertEqual(search.visible_masks(None, 2), ["0", "1"])
        for value, count in [
            ("", None),
            ("-1", None),
            ("0,0", None),
            ("0,,1", None),
            ("0,1", 1),
            (None, 0),
        ]:
            with self.assertRaises(ValueError):
                search.visible_masks(value, count)

    def test_plan_only_needs_no_gpu_or_checkpoint(self):
        result = subprocess.run(
            [
                sys.executable,
                str(EXPERIMENTS / "parallel_search.py"),
                "--devices",
                "0,2,4,6,8",
                "--plan-only",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        plan = json.loads(result.stdout)
        self.assertEqual(plan["candidates"], 588)
        self.assertEqual([p["device_mask"] for p in plan["workers"]], ["0", "2", "4", "6", "8"])

    def test_incomplete_or_corrupt_runs_cannot_publish_selection(self):
        config = manifest(search.matrix_jobs([27], ["up_proj"], [0.1, 0.01]))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            publish(root, config, {"candidate_id": "baseline"}, directory=root)
            first, second = search.expected_candidates(config)
            record = publish(root, config, first)
            with self.assertRaises(ValueError):
                search.collect(root, config)
            self.assertFalse((root / "selection.json").exists())
            publish(root, config, second)
            (root / record["examples_file"]).write_text("corrupted")
            with self.assertRaises(ValueError):
                search.collect(root, config)
            self.assertFalse((root / "selection.json").exists())

    def test_selection_uses_completion_accuracy_then_loss_then_stable_order(self):
        config = manifest(search.matrix_jobs([27], ["up_proj"], [0.1, 0.01]))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline = {"candidate_id": "baseline"}
            first, second = search.expected_candidates(config)
            publish(root, config, baseline, directory=root)
            publish(root, config, first)
            publish(root, config, second)
            self.assertEqual(search.collect(root, config)["candidate_id"], "baseline")
            publish(root, config, first, loss=1.0)
            publish(root, config, second, loss=1.0)
            self.assertEqual(search.collect(root, config)["candidate_id"], first["candidate_id"])
            publish(root, config, second, accuracy=1.0, loss=3.0)
            self.assertEqual(search.collect(root, config)["candidate_id"], second["candidate_id"])
            with (root / "results.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 3)
            self.assertFalse(search.read_json(root / "summary.json")["test_evaluated"])

    def test_resume_skips_only_verified_commit_markers(self):
        config = manifest(search.matrix_jobs([27], ["gate_proj"], [0.1, 0.01]))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = search.expected_candidates(config)
            record = publish(root, config, first)
            (root / "candidates" / (second["candidate_id"] + ".jsonl.partial")).write_text(
                "partial"
            )
            pending = search.remaining_jobs(root, config)
            self.assertEqual(pending[0]["ranks"], [0.01])
            record["manifest_id"] = "other-run"
            search.atomic_json(root / "candidates" / (first["candidate_id"] + ".json"), record)
            with self.assertRaises(ValueError):
                search.remaining_jobs(root, config)

    def test_invalid_worker_baseline_blocks_final_outputs(self):
        config = manifest(search.matrix_jobs([27], ["gate_proj"], [0.1]))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            publish(root, config, {"candidate_id": "baseline"}, directory=root)
            publish(root, config, search.expected_candidates(config)[0])
            extra = root / "workers/attempt000/slot000"
            record = publish(root, config, {"candidate_id": "baseline"}, directory=extra)
            (root / record["examples_file"]).unlink()
            with self.assertRaises(FileNotFoundError):
                search.collect(root, config)
            self.assertFalse((root / "selection.json").exists())

    def test_three_real_subprocesses_isolate_visibility_and_collect_then_resume(self):
        config = manifest(search.matrix_jobs([26, 27], search.PROJECTIONS, [0.1, 0.01]))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            search.atomic_json(root / "run.json", config)
            fake = root / "fake_worker.py"
            fake.write_text(
                "import os, sys\n"
                f"sys.path.insert(0, {str(Path(__file__).parent)!r})\n"
                "from test_parallel_laser import publish\n"
                "import parallel_search as s\n"
                "from pathlib import Path\n"
                "plan = s.read_json(sys.argv[1])\n"
                "assert os.environ['CUDA_VISIBLE_DEVICES'] == plan['device_mask']\n"
                "root = Path(plan['root'])\n"
                "config = s.read_json(root / 'run.json')\n"
                "publish(root, config, {'candidate_id':'baseline'}, directory=Path(sys.argv[1]).parent)\n"
                "if plan['slot'] == 0 and not (root / 'baseline.json').exists():\n"
                "    publish(root, config, {'candidate_id':'baseline'}, directory=root)\n"
                "for job in plan['jobs']:\n"
                "    for x in s.expected_candidates({'jobs':[job]}):\n"
                "        publish(root, config, x)\n"
            )
            plans = []
            for assignment in search.partition(config["jobs"], ["2", "5", "GPU-fake"]):
                path = root / "workers/attempt000" / f"slot{assignment['slot']:03d}/plan.json"
                search.atomic_json(
                    path, {**assignment, "root": str(root), "worker_id": str(assignment["slot"])}
                )
                plans.append(path)
            search.launch_workers(plans, worker_command=[sys.executable, str(fake)])
            self.assertEqual(search.remaining_jobs(root, config), [])
            self.assertEqual(search.collect(root, config)["candidate_id"], "baseline")
            self.assertEqual(search.read_json(root / "summary.json")["completed_candidates"], 12)
            # Simulate one interrupted result and redistribute the remainder onto one GPU.
            missing = search.expected_candidates(config)[0]
            (root / "candidates" / (missing["candidate_id"] + ".json")).unlink()
            pending = search.remaining_jobs(root, config)
            self.assertEqual(sum(len(j["ranks"]) for j in pending), 1)
            (assignment,) = search.partition(pending, ["7"])
            path = root / "workers/attempt001/slot000/plan.json"
            search.atomic_json(path, {**assignment, "root": str(root), "worker_id": "resume"})
            search.launch_workers([path], worker_command=[sys.executable, str(fake)])
            self.assertEqual(search.remaining_jobs(root, config), [])
            self.assertEqual(search.collect(root, config)["candidate_id"], "baseline")
            self.assertEqual(search.read_json(root / "summary.json")["completed_candidates"], 12)

    def test_worker_failure_is_reported_and_siblings_are_terminated(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fake = root / "fail_worker.py"
            fake.write_text(
                "import json, sys, time\n"
                "p = json.load(open(sys.argv[1]))\n"
                "if p['slot'] == 0: sys.exit(3)\n"
                "time.sleep(30)\n"
            )
            plans = []
            for slot in range(2):
                path = root / f"slot{slot}/plan.json"
                search.atomic_json(
                    path, {"slot": slot, "device_mask": str(slot), "worker_id": str(slot)}
                )
                plans.append(path)
            with self.assertRaises(RuntimeError):
                search.launch_workers(plans, worker_command=[sys.executable, str(fake)])
            self.assertFalse((root / "selection.json").exists())


if __name__ == "__main__":
    unittest.main()
