# Completed LASER calibration figures

All **588 interventions** are complete. The directory keeps its original
`partial-figure2` name for link continuity; its figures now cover the full grid.
Each intervention uses the same **13,151 calibration prompts**. Test data remains
untouched.

- [Loss by layer](loss.png) / [PDF](loss.pdf).
- [Accuracy by layer](accuracy.png) / [PDF](accuracy.pdf).
- [Loss versus accuracy](loss-vs-accuracy.png) / [PDF](loss-vs-accuracy.pdf).
- [Scatter data](loss-vs-accuracy.csv) and [computed analysis](analysis.json).
- [Run report and original aggregate files](../runs/2026-10-24-qwen3-0.6b-counterfact/README.md).

## Regenerate from the saved run

From the repository root:

```bash
UV_CACHE_DIR=/tmp/nyu-final-project-uv-cache \
MPLCONFIGDIR=/tmp/nyu-final-project-matplotlib \
uv run --project science-dl/final-project --locked python \
  science-dl/final-project/experiments/laser/partial-figure2/plot_results.py
```

The checked-in Python script reads `results.json`, `run.json`, and `summary.json`
directly from the committed run directory. It verifies the archived file hashes,
grid coverage, manifest IDs, example counts, and restoration flags.
No metric values, annotations, quadrant counts, or baseline values are pasted
into the plotting code. Annotation identities and all derived values are
computed from the run results. Earlier partial CSV/JSON inputs were removed.

Use `--run PATH` to render another collected run and `--output PATH` for a
separate output directory. This command requires no GPU, model weights, raw
dataset, or per-example generations. It regenerates all three PNG/PDF figures,
the derived scatter CSV, and `analysis.json`.

## Reading the figures

The layer plots separate `gate_proj`, `up_proj`, and `down_proj`. Dashed lines
show the unchanged model; colors identify rank removed, so `rho=0.01` means
99% removed. Shared vertical scales allow comparison across panels.
Both use a baseline-centered **asinh y-scale**, approximately linear near
baseline and compressed farther away. Transition widths are 0.1 nats for loss
and 0.5 percentage points for accuracy. Labels retain original metric values;
all observations remain visible.

In the scatter, positive means improvement on either axis: x is baseline loss
minus intervention loss, and y is intervention accuracy minus baseline accuracy
in percentage points. The star at the origin is the unchanged model. Color
identifies rank removal; marker shape identifies projection. The upper-right
quadrant improves both metrics; the other quadrants separate trade-offs.
Both axes use asinh scaling, labeled explicitly. Counts are strict observed
calibration differences, not significance tests. Annotated points maximize
accuracy and loss improvement, respectively.

The layout follows the idea of LASER's Figure 2, but the model is Qwen3-0.6B
Base. Loss averages teacher-forced gold-answer token cross-entropy; accuracy
uses greedy completion-only answer matching. These are calibration results,
not GPT-J replication values or held-out generalization results.
