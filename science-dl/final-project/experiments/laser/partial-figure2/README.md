# Partial Figure-2-style LASER results

Snapshot: **October 24, 2026, 6:53 PM Eastern** (22:53 UTC), **412/588**
completed interventions, each scored on all **13,151 calibration prompts**.
The search continues independently; these files are a fixed snapshot.

- [Loss plot](loss.png) / [PDF](loss.pdf): token-mean answer cross-entropy,
  with a separate panel per Qwen MLP projection.
- [Accuracy plot](accuracy.png) / [PDF](accuracy.pdf): completion-only answer
  accuracy, the actual search selection metric.
- [Loss-versus-accuracy scatter](loss-vs-accuracy.png) / [PDF](loss-vs-accuracy.pdf):
  changes from baseline, positive meaning improvement on both axes.
- [Scatter data](loss-vs-accuracy.csv): candidate IDs, original metrics, and changes.
- [Metrics](metrics.csv) and [provenance/baseline](snapshot.json).

The dashed line is the unchanged model; colors show **rank removed**, so
`rho=0.01` means 99% removed. Gray bands mark layers with no completed
candidates in that projection. Missing individual rank settings are omitted,
and curves never bridge unfinished layers. Shared vertical scales allow
comparison across panels. Both plots use a baseline-centered **asinh y-scale**:
approximately linear close to baseline, with large deviations compressed.
The transition widths are 0.1 nats for loss and 0.5 percentage points for
accuracy. Axis labels retain the original metric values; all completed points
remain within the displayed limits. No observations are clipped or filtered.
This expands small improvements without letting large regressions dominate
the vertical range. The nonlinear scale is labeled on each figure.

The scatter uses the same 412-result snapshot as the layer plots. Each point is
one layer/projection/rank setting; color identifies rank removal and shape
identifies projection. The upper-right quadrant contains **54 interventions
across 20 distinct matrices that improve both accuracy and loss**. There are
25 accuracy-only improvements, 100 loss-only improvements, 229 regressions on
both, and 4 points tied with baseline on at least one metric.
Counts describe strict observed calibration differences, not significance tests.
The best-accuracy and best-loss candidates are annotated. Both axes use asinh
scaling, with zero marking the unchanged baseline; all points remain visible.

This adapts the organization of LASER's Figure 2 (archived paper, PDF page 5),
which plots GPT-J/CounterFact loss by layer, matrix type, and reduction.
Our model is Qwen3-0.6B Base, and our loss averages gold-answer token
cross-entropy under teacher forcing. Our completion accuracy is a separate
metric. These partial calibration plots are not a reproduction of GPT-J's
reported values or evidence about held-out test performance.

At this snapshot, the best accuracy is **23.504%** at layer 27 `up_proj`,
retaining 80% of rank (20% removed), versus **19.884%** unchanged. This is
**+3.620 percentage points**, or **476 additional correct calibration answers**.
The strongest reductions are not the best observed setting here; substantial
coverage is still missing. Accuracy and answer loss need not improve together.

## Refresh

From the repository root, snapshot the live run and regenerate PNG/PDF outputs:

```bash
UV_CACHE_DIR=/tmp/nyu-final-project-uv-cache \
MPLCONFIGDIR=/tmp/nyu-final-project-matplotlib \
uv run --project science-dl/final-project --locked --no-sync python \
  science-dl/final-project/experiments/laser/partial-figure2/plot_results.py \
  --run .build/laser/parallel-sweep
```

Omit `--run` to reproduce the figures from the committed CSV and snapshot JSON.
Use `--output PATH` to write a separate snapshot. The script reads only atomic
completed candidate JSON records and does not stop, change, or evaluate the run.
No prompts, completions, weights, or held-out results are included.
