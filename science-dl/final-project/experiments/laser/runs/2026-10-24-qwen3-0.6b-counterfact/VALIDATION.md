# Completed-results validation

No model evaluation, training, or held-out test access was needed to prepare
these artifacts.

- Archived JSON outputs match the original `.build/laser/parallel-sweep` files
  byte-for-byte. The combined CSV has identical parsed fields; only CRLF line
  endings were normalized to LF. `archive.json` records both source and archived
  checksums, plus original run/status timestamps.
- All archived input hashes pass. Coverage is exactly the expected 588 distinct
  candidates. Manifest IDs and calibration example counts agree; every
  intervention records exact restoration. Final collection had already verified
  the external per-example generation hashes.
- The plots load aggregate values directly from the saved run's `results.json`;
  baseline, annotations, scatter changes, counts, and matrix identities are
  calculated from those records.
- Regeneration to `/tmp/laser-final-reproduction`, using only the committed run
  files, produced byte-identical versions of **all three PNGs**, the scatter CSV,
  and `analysis.json`. PDF creation timestamps are not used as reproducibility
  checks.
- All three PDFs contain one page and the `588/588` heading. Their pages were
  rendered with a temporary uv-managed PyMuPDF 2.0 environment and visually
  inspected: labels, legends, nonlinear scales, full point coverage, and
  annotations are readable.
- Ruff checks and formatting pass for the plotting script. The combined project
  suite passes: **83 tests and 5 subtests** (11.98 seconds in the CPU environment).
- Staged whitespace checks pass.

From the repository root, regenerate the figures and run the relevant checks:

```bash
uv run --project science-dl/final-project --locked python \
  science-dl/final-project/experiments/laser/partial-figure2/plot_results.py

uv run --project science-dl/final-project --locked ruff check \
  science-dl/final-project/experiments/laser/partial-figure2/plot_results.py

OMP_NUM_THREADS=4 uv run --project science-dl/final-project --locked pytest -q \
  science-dl/final-project/tests
```
