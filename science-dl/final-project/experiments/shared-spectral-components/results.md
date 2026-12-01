# Shared spectral movement in Qwen3-0.6B

On the eight selected task checkpoints, **115 of 86,016 components** were
attenuated by at least 0.05 from initialization in six or more tasks. The
rank-matched shuffle expected 28.86 such components, about one quarter of the
observed count. Shared attenuation is uncommon in absolute terms (0.134%) and
occurs more often than this null predicts.

| Unit | Movement | Observed | Shuffle mean | Central 95% of shuffle counts |
| --- | --- | ---: | ---: | ---: |
| 86,016 individual components | Decrease by at least 0.05 | 115 | 28.86 | 18.95–40.00 |
| 86,016 individual components | Increase by at least 0.005 | 18,741 | 15,879.66 | 15,733.65–16,042.15 |
| 86,012 units after grouping near ties | Decrease by at least 0.05 | 115 | 29.64 | 21.00–39.00 |
| 86,012 units after grouping near ties | Increase by at least 0.005 | 18,739 | 15,884.19 | 15,750.50–16,036.10 |

![Observed attenuation agreement minus the mean within-band shuffle count by layer and projection](shared-attenuation.png)

Each shuffle independently permutes a task's signed movements inside one
matrix and rank quartile. The analysis uses 199 draws with seed 33034 and
groups consecutive singular values when the adjacent gap is at most
(10^{-5}) times the larger value for the near-tie sensitivity check.
All eight saved initializations agree exactly. The increase threshold
captures movement toward one from the near-open initialization. Unchanged
gates contribute to neither direction. The two directions use different
thresholds and their absolute counts answer different questions.

The cohort uses seven original supervised selections and the independently
accepted TruthfulQA T/F selection at update 117. Basis identities match
across all 84 ordered matrices. Leaving one task out yields 22–57 components
at the same agreement fraction (six of the seven remaining tasks). The eight
donor-only median attenuation arrays implement the proposed Ticket 034
rule and contain 22,782–26,569 nonzero values per fold. That rule requires
four of seven decreases greater than zero, so it selects a broader pattern
than the six-task, 0.05 agreement count. The arrays are candidate
interventions for evaluation, and this run contains no performance evidence
about them.

The shuffle comparison is conditional on these fitted gates. The task fits
use one seed each, and the Bios tasks share fitting inputs. Shared movement
does not establish stability across seeds, transfer across model sizes, or
benefit on a held-out task. Those performance comparisons belong to
[Ticket 034](../../tickets/034-held-out-shared-spectral-transfer.md).

## Distribution of final gate weights

![Final gate-weight histograms for all eight tasks and the pooled distribution](gate-weight-distributions.png)

Each task contributes all 86,016 selected gate weights. The pooled panel has
688,128 values. Every panel uses identical bins of width 0.02 and a logarithmic
vertical axis so the low-weight tail remains visible. The dashed line marks
the shared 0.99 initialization. In the pooled distribution, the median is
0.996, 81.8% of values are at least 0.95, and 0.8% are at most 0.05.
[Plot script](plot_gate_distributions.py) reads the verified coordinate
archive below.

## Reproduction and evidence

[Analysis code](../../shared_spectral_components.py) was frozen at
`b8347f7` before running on CPU on Floodcity. Run from the experiment
source directory with the locked dependencies:

```sh
CUDA_VISIBLE_DEVICES='' uv run --locked --no-sync python shared_spectral_components.py \
  --artifacts /millcreek/home/sunil/nyu-artifacts/science-dl \
  --output /path/to/new/output-directory
```

The verified run lives at
`/millcreek/home/sunil/nyu-artifacts/science-dl/ticket033/agreement-b8347f7-r1/`
on shared storage. The summary records all source artifact hashes, matrix-band
counts, null intervals, and held-out fold summaries.

| Artifact | SHA-256 |
| --- | --- |
| `summary.json` | `807be97dfb63a404731be66b611a3fda5730bf5fa291ed59ffc479fc2e1f6fde` |
| `coordinates.npz` | `3e9ab6e1b3d89bf35576fdfcdeeddcf4561b3c46b355293b5d6adc155b747cfe` |
| `shared-attenuation.png` | `ce3479e8b743e02777e578bb3a726b85a7f96221a76526695d0874c52a4eafc0` |

A separate check recomputed movements and agreement from the arrays, checked
the shared initialization, rebuilt all eight donor-only medians by sorting
the remaining seven donors, and verified output hashes. The figure was
visually inspected. No model scoring, training, or GPU work was used.
