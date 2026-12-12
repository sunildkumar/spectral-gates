# Does a matrix learn similar gate profiles across tasks?

There is a descriptive matrix-identity signal, stronger after separating pattern
from change magnitude. It does not appear as clean, separated matrix-specific
clusters in these plots. The effect also differs substantially across tasks.

The raw display retains **672 separate interventions: 84 matrices × eight tasks**.
Every intervention retains its original 1024 gate values and task/layer/projection
identity. No intervention vectors are averaged or concatenated. The separate
pattern view has 588 nonzero directions; all 84 TruthfulQA step-zero controls
remain explicit undefined-direction records and appear in the raw plot.

Open the [hover viewer](index.html) to identify individual points and compare
all settings. The primary setting, declared before execution, is perplexity 15,
initialization 0. The two panels always show identical coordinates with different
labels: matrix identity on the left, task identity on the right.

![All 672 raw interventions](figures/raw-perplexity15-seed0.png)

![All 588 nonzero pattern directions](figures/pattern-perplexity15-seed0.png)

## Exact-distance evidence

These statistics use the original 1024D RMSE among the 588 nonzero interventions,
independently of t-SNE. Candidates exclude the source task when testing whether a
matrix repeats its pattern across tasks. The candidate-count baselines are 1/84
across all matrices and 1/28 when restricting candidates to the same projection.
They are descriptive reference rates, not significance tests.

| Representation | Same-matrix cross-task nearest neighbor | Same projection: same-matrix neighbor | Matrices with smaller within-matrix mean distance | Median within / matched cross distance |
|---|---:|---:|---:|---:|
| Raw gates | 3.06% vs 1.19% baseline | 5.61% vs 3.57% baseline | 54/84 | 0.9848 |
| RMS-normalized changes | 11.39% vs 1.19% baseline | 20.07% vs 3.57% baseline | 70/84 | 0.9927 |

The normalized cross-task nearest-neighbor rate is 9.57 times its candidate
baseline, or 5.62 times baseline under the same-projection control. Most nearest
neighbors nevertheless belong to other matrices. Mean-distance advantages are
small: the median normalized within-matrix mean is only about 0.7% below its
matched cross-matrix reference.

For mean-distance comparisons, every within-matrix task pair is compared with
the same task pair in other matrices of the same projection, in both directions.
All 84 matrix results and all 21 eligible task pairs per matrix are retained in
[matrix-coherence-pattern.jsonl](matrix-coherence-pattern.jsonl) and the matching
[raw archive](matrix-coherence-raw.jsonl).

The same-matrix nearest-neighbor rate varies across source tasks:

| Source task | Raw | Normalized pattern |
|---|---:|---:|
| Bios gender | 3.57% | 5.95% |
| Bios profession | 3.57% | 8.33% |
| CounterFact | 1.19% | 21.43% |
| Epistemic | 2.38% | 4.76% |
| FEVER | 4.76% | 2.38% |
| HotpotQA | 1.19% | 2.38% |
| WikidataQA | 4.76% | 34.52% |

Thus the result is strongest for CounterFact and WikidataQA source points.
It does not establish that every matrix learns one task-independent intervention.
The full per-point k=1/k=5, matrix/task-label and projection-control outcomes are
in [neighbors-pattern.jsonl](neighbors-pattern.jsonl) and
[neighbors-raw.jsonl](neighbors-raw.jsonl).
Each point groups its eight statistics in one readable record. The
[formatting proof](archive-formatting.json) verifies all 9,408 original records
are recovered exactly by flattening the 1,176 grouped records, retaining the
original byte hashes and canonical parsed-data digests.

## Projection fidelity and sensitivity

Exact scikit-learn t-SNE receives the complete original RMSE matrix directly:
no preliminary PCA truncation and no component standardization. Perplexities
5, 15 and 30 and random initializations 0 and 1 were all retained, producing
twelve t-SNE displays. Two separate global PCA references bring the total to
fourteen figures. All t-SNE runs used the declared 1000-iteration budget and
reached that limit; optimizer convergence is not claimed.

Across the six normalized t-SNE settings, exact five-neighbor overlap is
24.1–25.5%; the primary display retains 25.3%. This exceeds the global normalized
PCA's 1.46%, but leaves substantial neighborhood distortion. Global PCA's first
two components explain only 4.88% of raw variance and 1.30% of pattern variance.
The figures do not provide a reliable stand-alone clustering test.

Raw plots include 84 identical no-op vectors. Those controls can separate in
t-SNE despite being identical in full space, and their ties affect fidelity
statistics. The plot headers describe the displayed point set. The additional
[active-only diagnostics](active-embedding-diagnostics.jsonl) evaluate learned
points separately without refitting embeddings: primary raw overlap is 11.90%,
versus 1.05% for raw PCA. Pattern diagnostics already exclude no-ops.
Ties at a nearest-neighbor boundary receive equal fractional weight.

## Interpretation and verification

Across different matrices, coordinate i denotes each matrix's own i-th original
singular component. This comparison concerns spectral-rank intervention profiles;
it does not identify shared semantic features or equivalent weight changes.
There is one selected training seed per task, shared Bios fitting inputs, and
task differences in data, prompts and objectives. The two t-SNE initializations
are visualization initializations, not new training seeds. No stable-cluster,
causal or seed-robustness claim follows.

[audit.json](audit.json) verifies all 672 original vectors exactly against the
frozen source archive, checks both complete distance matrices independently
using CPU Torch, and binds all fourteen static/browser coordinate sets and point
identities to the archive. Seven scientific fixtures pass, including known
matrix/task grouping, projection controls and duplicate ties. Ruff passes.
All fourteen figures were visually inspected, including full-resolution primary
views; see [visual-review.json](visual-review.json).

The CPU run took 135.2 seconds wall time and 153.9 process CPU seconds, with two
numerical-library threads. No model inference, training, GPU use or new behavioral
evaluation occurred. Scikit-learn 1.9.1, SciPy 1.18.1 and NumPy 2.5.4 ran in a
temporary uv overlay without modifying the qualified shared runtime.

The complete durable archive is
`/millcreek/home/sunil/nyu-artifacts/science-dl/ticket026/matrix-identity-v1`.
It retains every vector and pattern, full distance rows and embedding coordinates.
[artifacts.json](artifacts.json) binds those larger files, compact repository
results and source/config hashes. The immutable source snapshot is from
`ac21df57d4cfdc4e9e4c87ea00a5d89ea2b9b60a`.

From the repository root, using fresh output/publication paths:

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  MPLCONFIGDIR=/tmp/matrix-identity-mpl UV_CACHE_DIR=/tmp/matrix-identity-uv \
  UV_PROJECT_ENVIRONMENT=/tmp/ticket024-peft-test \
  uv run --offline --no-sync --with 'scikit-learn==1.9.1' \
  --with 'scipy==1.18.1' --with 'numpy==2.5.4' \
  --project science-dl/final-project python \
  science-dl/final-project/matrix_identity_geometry.py \
  --source-publication science-dl/final-project/experiments/intervention-geometry \
  --output /millcreek/home/sunil/nyu-artifacts/science-dl/ticket026/NEW-RUN \
  --publish /tmp/NEW-PUBLICATION
```

Use the same environment to run
`python science-dl/final-project/audit_matrix_identity.py /tmp/NEW-PUBLICATION`.
For a regular project environment, the maintained `geometry-analysis` dependency
group supplies the locked numerical libraries. Offline execution assumes they
are already cached. The earlier fixed-matrix Ticket026 results remain separate.
