# Parallel runner validation

This is bounded implementation validation, not a calibration search or evidence
of held-out improvement. The full 588-candidate search has not been launched.

## GPU 0 smoke

The command in [PARALLEL.md](../PARALLEL.md) ran with `--offline`, batch size 8,
the first 8 calibration prompts, layer 27, all three MLP projections, and retained
fraction 0.01. Only GPU 0 was visible: a 24 GB RTX 4090. The model/tokenizer
revision, software, scientific configuration, and source hashes are in
[run.json](run.json); hardware metadata is under
`workers/attempt000/slot000/metadata.json`.

| Configuration | Completion accuracy | Token-mean answer CE | Evaluation seconds |
| --- | ---: | ---: | ---: |
| Unchanged | 0.250 | 5.69691 | 0.577 |
| `gate_proj`, rank 10 | 0.375 | 6.13923 | 0.490 |
| `up_proj`, rank 10 | 0.375 | 6.94509 | 0.494 |
| `down_proj`, rank 10 | 0.125 | 8.55890 | 0.501 |

All three candidates passed single-matrix targeting, full FP32 SVD reconstruction,
frozen-parameter checks, and exact restoration. Per-example outputs and candidate
records are preserved. The bounded selection correctly breaks the gate/up
accuracy tie using answer CE. It is marked `full_calibration: false`; it must not
be used as a full-search selection. Eight prompts do not support a performance
claim or a new runtime estimate.

Repeating the same command with `--resume` completed from saved records,
without starting another worker or evaluating additional prompts. There remains
one worker attempt and exactly three committed candidate records; see
[resume-check.json](resume-check.json).

## Dispatcher and evaluator checks

All 21 CPU checks passed: 12 existing evaluator/SVD/provenance checks and 9 new
dispatcher/checkpoint checks. See [correctness.txt](correctness.txt). The new
suite exercises real subprocesses using fake evaluators, without GPU allocation:

- Complete, disjoint coverage of 588 candidates on 1, 2, 5, and 100 hypothetical
  devices, with each matrix's seven ranks kept together.
- Nonconsecutive numeric masks and UUID masks, with fresh subprocesses restricted
  to their assigned mask.
- Three concurrent workers, collection of 12 fake candidates, then redistribution
  and recomputation of one missing candidate on one different device.
- Worker failure and sibling termination.
- Incomplete/corrupt results rejected before selection; only verified committed
  candidates skipped on resume.
- Selection by completion accuracy, then CE, then stable baseline-first order.

Actual concurrent GPU execution, five 3090s, and a full calibration run remain
unmeasured. CPU dispatch checks do not establish multi-GPU throughput.

The dependency integration conflict noted at this checkpoint is now resolved
through separate CPU and LASER groups in the shared lockfile. The LASER group
preserves this validation's PyTorch 2.8.0+cu126 runtime. A different runtime still
requires separate validation before treating these measurements as representative.
