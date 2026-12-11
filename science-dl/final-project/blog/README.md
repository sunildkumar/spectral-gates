# SDL final project blog draft

The [post](./_posts/2026-04-27-spectral-gates.md) follows the official [ICLR 2026
Blog Track starter](https://github.com/iclr-blogposts/2026/blob/2fa70f963f227b82dc499c3cf43c3252149889c0/_posts/2026-04-27-distill-example.md).
It keeps the track's April 27 filename convention, Distill front matter, TOC,
figure includes, and bibliography layout. Copy `_posts/` and `assets/` into a
local checkout of the ICLR template to preview it with Jekyll. The date is the
template slot. This is an NYU course draft.

For a portable HTML reading copy without the Jekyll site, run these commands from
the repository root. The preview needs Pandoc and embeds the figures. The
matplotlib version is pinned for local figure regeneration.

```sh
uv run --isolated --with matplotlib==3.10.8 python science-dl/final-project/blog/make_figures.py
uv run --isolated --with pyyaml==6.0.3 python science-dl/final-project/blog/preview.py .build/sdl-final-blog/preview.html
```

## Figure evidence

- Figure 1 uses illustrative values for the three gate families.
- Figure 2 and the appendix use `figure-data/specialist-scores.csv`, extracted from
  the three native assessment tables and their flags at
  [55f8627](https://github.com/sunildkumar/nyu/blob/55f862746a27864c1054fba603fa3943786f352c/science-dl/final-project/results/scaling-progress-2026-10-30/main.tex).
  The plot subtracts the published base score from each method score. The
  transfer table uses the separate historical MC2 cohort reported in
  [2f5438d](https://github.com/sunildkumar/nyu/blob/2f5438d705561fd7da7a75da5e74aa8cb3d3bc4f/science-dl/final-project/experiments/scaling/cross-scale/README.md).
- Figure 3 uses `figure-data/transfer-specialists-0.6b.csv`, the 64 independent-gate
  records for 0.6B extracted from the pinned
  [historical transfer grid](https://github.com/sunildkumar/nyu/blob/2f5438d705561fd7da7a75da5e74aa8cb3d3bc4f/science-dl/final-project/experiments/scaling/cross-scale/cells.jsonl).
- Figure 5 is the archived [gate distribution figure](https://github.com/sunildkumar/nyu/blob/461a9e0ef867604aff728b9273859b2a11b7d2d4/science-dl/final-project/experiments/shared-spectral-components/gate-weight-distributions.png).
- `figure-data/joint.csv` contains `paired_joint_minus.specialist` from the two
  [joint paired summaries](https://github.com/sunildkumar/nyu/tree/1bda9b147e4a0a1c4bc26281d90402e473b9de45/science-dl/final-project/experiments/joint-spectral-gate).
- `figure-data/transfer.csv` contains `median_vs_base` from the
  [held-out median summary](https://github.com/sunildkumar/nyu/blob/7c479f750cdac51a4dc9bb1b379d649366c906c4/science-dl/final-project/experiments/held-out-spectral-transfer/paired-summary.json)
  and `minus_base` for `sparse-held-out` and `union-held-out` from the
  [sparse transfer summary](https://github.com/sunildkumar/nyu/blob/01a68208f049a0d780b866849613b75dd7d59704/science-dl/final-project/experiments/sparse-spectral-transfer/paired-summary.json).
  Figures 4 and 6 multiply those stored score differences and interval limits
  by 100 to display percentage points.
- `figure-data/fever-learned.csv` contains the verified initialization and 14
  checkpoint observations per learned method from the shared Ticket 039
  `full-v1/<method>/result.json` exports. The hashes are in the
  [completed learned-arm report](https://github.com/sunildkumar/nyu/pull/142).
  Figure 7 shows the raw checkpoint scores and their running maxima. The
  dotted line marks the 1-PFLOP comparison in the text.
