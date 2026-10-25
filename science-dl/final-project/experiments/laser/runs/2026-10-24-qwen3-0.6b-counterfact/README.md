# Completed Qwen3-0.6B Base LASER calibration search

The full **588-intervention calibration search completed on October 24, 2026**
at approximately **9:34 p.m. Eastern** (October 25, 01:34 UTC).
The original run directory is `.build/laser/parallel-sweep`.
This archive contains aggregate results, scientific configuration, selection,
worker baselines, and both attempts' job plans. **Held-out testing remains unrun**;
ticket 001 is not yet complete.

## Results

Each row is evaluated on the same **13,151 calibration prompts**.

| Configuration | Completion accuracy | Answer cross-entropy, nats/token |
| --- | ---: | ---: |
| Unchanged baseline | 19.8844% | 6.394129 |
| Selected: layer 27 `up_proj`, 80% rank retained | **23.5039%** | 6.352504 |
| Lowest loss: layer 26 `down_proj`, 60% rank retained | 20.4851% | **6.124202** |

The selected intervention improves calibration accuracy by **3.6195 percentage
points** (476 additional correct prompts). Selection uses maximum completion
accuracy, minimum token-mean answer cross-entropy as the tie-breaker, then the
original stable grid order. `selection.json` records this candidate; the
lowest-loss configuration is a descriptive secondary result, not an additional
test-selected model.

- **89** interventions improve accuracy.
- **178** improve answer loss, including three tied with baseline accuracy.
- **61 interventions across 24 distinct layer/projection matrices improve both.**
- Strict scatter quadrants: 61 improve both, 28 improve accuracy but worsen loss,
  114 improve loss but worsen accuracy, and 381 worsen both. Four candidates
  lie on a baseline boundary and are counted separately.

These are comparisons of observed calibration metrics, not significance tests
or held-out generalization claims. Matrices were intervened on individually;
their benefits need not compose. The largest accuracy improvement occurs with
20% rank removal, not the strongest truncation searched.

## Protocol and execution

- Model: `Qwen/Qwen3-0.6B-Base`, model/tokenizer revision
  `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`.
- CounterFact uses upstream processing/order and the first 20% for calibration;
  the remaining 52,606 prompts are untouched test data. Fact/paraphrase boundary
  crossing is documented in the [protocol](../../README.md).
- Grid: 28 layers × `gate_proj` / `up_proj` / `down_proj` × retained fractions
  `0.9, 0.8, 0.6, 0.2, 0.1, 0.05, 0.01`. Every candidate starts from unchanged
  frozen weights; full reduced FP32 SVD with CUDA `gesvd` is reused across ranks.
- Greedy raw-prompt completion, at most 10 new tokens; primary accuracy matches
  the normalized answer in completion-only text. Prompt-inclusive accuracy is
  diagnostic. Loss is teacher-forced gold-answer token cross-entropy.
- Two RTX 4090s, batch 128, FP32 eager execution, TF32 off, deterministic seed 0.
  The separate LASER environment uses PyTorch 2.8.0+cu126; exact package versions
  and allocator settings are in `run.json`.
- The first attempt proceeded from early layers. At the owner's request it was
  stopped after 58 completed candidates, then resumed from late layers. Completed
  candidates were retained. `worker-plans/` records both attempts and the
  resumed dispatcher's checksum/order. Scientific grid and selection order
  remained unchanged.
- Run creation to final status was about **9.0 hours**, including interruption
  and restart (from the original run/status file timestamps). The earlier
  two-GPU estimate was 8.6 hours; no new sweep was run to generate this report.

Final collection verified the completed candidate records and per-example
checksums before publishing outputs. `summary.json` reports 588/588 candidates,
full calibration, worker baseline accuracy agreement, and `test_evaluated=false`.

## Files and reproducible figures

- [`results.json`](results.json): unchanged collected baseline and all 588
  candidate records, including exact metrics, timings, ranks, integrity checks,
  source generation-file locations, and generation-file checksums.
- [`results.csv`](results.csv): combined table, with line endings normalized to LF.
- [`run.json`](run.json): scientific manifest and numerical/software configuration.
- [`summary.json`](summary.json), [`selection.json`](selection.json),
  [`baseline.json`](baseline.json), and [`status.json`](status.json): original outputs.
- [`archive.json`](archive.json): checksums of committed files, original source
  checksums, and the CSV line-ending normalization.
- [`worker-plans/`](worker-plans): original disjoint assignments and execution order.
- [`worker-metadata/`](worker-metadata): original GPU, driver, CUDA, and software records.
- [`VALIDATION.md`](VALIDATION.md): archive parity, plot regeneration, PDF review,
  and project-check results.

Per-example JSONL generations, dataset, model files, and caches remain outside
Git at their recorded paths. Their checksums are retained; their absence from a
normal clone does not prevent reading results or regenerating figures.

The [three figures and plotting script](../../partial-figure2/README.md) read this
run's collected JSON directly. Run from the repository root:

```bash
uv run --project science-dl/final-project --locked python \
  science-dl/final-project/experiments/laser/partial-figure2/plot_results.py
```

The script computes every plotted metric, baseline, annotation, outcome count,
and scatter coordinate from the saved run. It needs no GPU, raw dataset, or
model. `--run PATH --output PATH` selects another collected run and destination.
The historical partial-snapshot inputs have been removed to avoid competing
sources of results.
