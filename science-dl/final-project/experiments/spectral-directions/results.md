# Gates, LoRA, and LASER in the original Qwen3 SVD basis

The matched Qwen3-0.6B task checkpoints show little alignment between the
weight changes learned by spectral gates and rank-1 LoRA. Across the seven
tasks with learned updates, median within-matrix cosine similarity is
**0.035–0.067** between LoRA's paired-direction change and the gate change
relative to initialization. **99.965–99.967% of LoRA's squared update norm**
lies outside the 1,024 paired directions. This is a statement about weight
geometry, with no direct implication for functional similarity.

The CounterFact gates' most attenuated coordinates have only modest overlap
with the archived LASER tails. Across 84 per-matrix choices, mean recall is
**27.49%**, compared with **26.27%** expected from an equal-size random set.
For the original global LASER winner, overlap is **41 of 205 components
(20.00%)**, compared with **20.02%** expected. These are historical calibration
choices, with no new evaluation.

## Matched task gates and LoRA

| Task | Median signed cosine with learned gate | LoRA energy mixed within reduced basis | LoRA energy outside reduced basis |
| --- | ---: | ---: | ---: |
| CounterFact | 0.067 | 33.71% | 66.25% |
| HotpotQA | 0.051 | 33.59% | 66.38% |
| FEVER | 0.035 | 33.90% | 66.06% |
| Bios gender | 0.047 | 33.92% | 66.05% |
| Bios profession | 0.041 | 33.77% | 66.20% |
| Epistemic | 0.050 | 33.74% | 66.23% |
| WikidataQA | 0.049 | 33.77% | 66.20% |
| TruthfulQA (historical MC2) | — | — | — |

Each median uses 84 matrices. The gate change is measured relative to the
near-open initialization, rather than attributing initial attenuation to
learning. In these historical checkpoints, TruthfulQA selected step zero.
Its gate already attenuates all coordinates by about 1% at initialization, so
its learned change and the LoRA update are zero. The corresponding angles and
energy shares are undefined.

The decomposition uses full squared Frobenius norm as the denominator. The
first share counts off-diagonal couplings inside the reduced SVD coordinates.
The second share captures the rest of the update outside the reduced basis,
including rectangular complements. Their sum is the share outside the paired
directions. For context, the paired coordinates are 1,024 of the 3,145,728
orthonormal matrix-space coordinates in each target, about **0.0326%**. A
hypothetical isotropic weight update would have that expected energy share in
the paired coordinates. This is a dimensional reference, not a statistical
test of the learned rank-1 updates.

## CounterFact attenuation and LASER

| LASER calibration choice | Matrices | Mean gate recall | Equal-size random expectation | Difference (pp) |
| --- | ---: | ---: | ---: | ---: |
| Best candidate separately for every matrix | 84 | 27.49% | 26.27% | +1.21 |
| Choices that strictly improve calibration accuracy over the base | 35 | 35.75% | 34.44% | +1.31 |
| Original global winner, layer 27 `up_proj` | 1 | 20.00% | 20.02% | −0.02 |

The LASER choices come from the archived grid that edited one matrix at a
time. We pick the highest calibration accuracy per matrix, then lowest answer
CE, then first archived grid position. We compare the corresponding removed
tail with the same number of largest gate attenuations on that matrix, with
ties resolved by original component order. One matrix has a gate tie at the
selection boundary. The uniform reference is conditional on each mask size.
Its expectation is less informative for very large masks, which overlap
substantially regardless of order. No LASER masks are attributed to the
other seven tasks.

The per-task medians of the Spearman correlation between original rank
(larger index means a smaller singular value) and attenuation span
**−0.007 to +0.016** across active tasks. This summary does not rule out
rank effects in particular matrices. It and the LASER results describe rank
patterns in one saved decomposition. Individual coordinates in nearly
degenerate singular subspaces can change under rotations.

## Evidence and reproduction

The analysis verifies the frozen transfer plan, selected-report and checkpoint
hashes, matched fitting and validation identities, exact original-factor
hashes, and all 84 source weight hashes against the pinned base tensor file.
LoRA's coordinate change is computed directly from its saved rank-1 factors.
The paired projection and its residual are accumulated in float64. Five
targeted CPU cases covered square and both rectangular orientations,
a zero update, exact attenuation of one component, a rectangular complement,
and equal-count LASER masks. The 672 observed task/matrix records and 84
CounterFact masks use historical single fits. They are descriptive and do not
represent independent seed replications.

[Ticket 042](../../tickets/042-spectral-direction-comparison.md) ·
[CPU implementation](../../compare_spectral_directions.py) ·
[Summary](summary.json) · [Provenance and output hashes](provenance.json)

The exact coordinate vectors and per-matrix records remain at the
hash-bound paths in provenance. Run from the project directory with the
maintained locked CPU/analysis environment. The output directory must be new.

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  uv run --no-sync --locked --no-default-groups --group cpu --group dev --group recovery-data \
  python compare_spectral_directions.py \
  --plan /millcreek/home/sunil/nyu-artifacts/science-dl/ticket025/execution-v1/plan.json \
  --laser-archive experiments/laser/runs/2026-10-24-qwen3-0.6b-counterfact \
  --output /millcreek/home/sunil/nyu-artifacts/science-dl/ticket042/reproduction
```
