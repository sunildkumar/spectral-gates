# Frozen cross-task transfer

[Verified results](results.md): all 192 selected cells, three shared controls,
secondary TruthfulQA variants and the bounded [gate analysis](gate-analysis/results.md)
are complete. [Artifact references](artifacts.json) retain exact executed sources,
raw reports, checks, costs and checkpoint identities. PR #97 remains unmerged.

Evaluate the eight selected independent-gate models, eight selected cutoff
models and eight selected rank-1 PEFT LoRA models on the same eight destinations.
The required result is three separate 8×8 matrices (192 selected cells), without
training or choosing checkpoints from transfer performance. LoRA is a required
third matrix, with its larger 344,064-parameter budget disclosed beside 86,016
independent parameters and 84 cutoff parameters.

## Protocol

`transfer_campaign.py` consumes the published 023 and 024 registries and replays
the frozen 022 contract. Its common-transfer assessment excludes the three
CounterFact facts and three WikidataQA groups named by that contract. CounterFact
therefore has 2,622 rows/874 groups and WikidataQA 2,820 rows; incompatible
reference diagonals or baselines are never substituted.

The remaining primary columns are HotpotQA (2,204 rows/groups), FEVER (1,964),
Bios Gender (5,948 rows/5,945 biography groups), Bios Profession (2,867/2,864),
Epistemic Reasoning (300) and TruthfulQA MC2 (124 questions). Shared Bios fitting
biographies are excluded by the common assignment. TruthfulQA MC1 (124 questions)
and pointwise scoring (855 statements from the same 124 questions) are secondary.
Only MC2 receives one macro weight. Each source macro requires all eight primary
columns; no missing-column average is permitted.

The untouched base and each gate family's untrained near-open checkpoint are
three shared controls. All gate sources must have identical initialization
parameter hashes within family, and every gate checkpoint must reference the
same original 84 factors. LoRA's previously verified zero-update identity uses
the base control. Controls and all diagonals are scored freshly with the same
batch, runtime, membership and protocol as off-diagonal cells. This avoids
unproven compatibility of historical cached reports. No reserved CounterFact
test facts enter the contract.

The frozen plan has 27 model jobs, each with eight primary and two secondary
destination measurements: 216 primary and 54 secondary measurements including
shared controls. Before full scoring, qualification checks the base and one
selected checkpoint per family on the first whole group of every destination,
twice. Every model job repeats those deterministic fixtures before scoring.
Codecs validate backbone, ordered target and checkpoint identities; all
parameters and buffers are hashed before/after scoring, and restoring the
intervention must recover the original frozen model hash.

Gate and control jobs run first. The shared queue admits LoRA jobs only after
every gate/control job completes successfully. One process owns each allocated
host/UUID lease, scoring independent model jobs. Failed jobs are retained for
review, never silently reclaimed. Seven explicit host-qualified launchers use
the existing PEFT 0.21.0 runtime with `uv run --no-sync`. They neither mutate an
active environment nor upload prompts, weights or credentials. This evaluator
writes durable local evidence and does not require W&B authentication.

## Analysis

`summarize_transfer.py` checks every full report, membership, coverage and metric
arithmetic before producing separate raw, base-delta and initialization-delta
heatmaps. It retains per-cell scores, supervised/scorer losses, row/group
counts, paired intervals, exact report/checkpoint/config references, costs,
source macros, diagonal/off-diagonal summaries and regressions.
Durations cover each model job's loading, fixture and scoring work. CUDA
allocated-memory counters accumulate within a persistent worker, so reported
running peaks bound individual-job memory use. Qualification durations and
memory observations remain separate from the full-grid costs.

Paired 95% percentile intervals use 2,000 bootstrap draws with seed 25, resampling
whole destination groups with replacement and retaining their row counts.
They condition on the selected checkpoints; eight heterogeneous tasks are not
independent replicates and no macro confidence interval or seed-robustness claim
is made. Monitoring and assessment sets were observed historically. Exact
identity exclusions do not establish semantic or pretraining decontamination.
Null and negative transfer are valid outcomes.

Optional gate comparisons follow completion of all three transfer matrices.
Predeclared descriptive hypotheses are stored in the frozen plan: similarity of
the Bios pair, concentration across layers/projections/spectral ranks, magnitude
versus pattern differences, and associations with symmetric/asymmetric transfer.
Use normalized outputs on the common original bases, initialization-centered
changes, raw and magnitude-normalized distances, and the no-op Truthful control.
Disclose coordinate weighting and avoid semantic localization, causal,
dataset-cluster or single-seed robustness claims. No clustering/embedding study,
suppression/amplification experiment or new fitting is included.

`analyze_transfer_gates.py` enforces the complete-report prerequisite before
loading learned gates. It reconstructs the existing spectral layer's normalized
FP32 gate outputs, then uses float64 descriptive arithmetic. Every one of the
84×1,024 original coordinates has equal weight; no singular-value, activation
or output-sensitivity weighting is implied. Pattern distances divide each
initialization-centered change vector by its RMS. A no-op has no normalized
direction and is excluded from those pair comparisons, while its raw distance
remains defined.

Concentration profiles partition squared gate-output changes by 28 layers,
three projections and four fixed contiguous rank quartiles. Raw and normalized
distances are related descriptively to mean bidirectional learned transfer and
absolute directional asymmetry. All declared Pearson/Spearman views are retained,
without independence p-values: pairs share tasks. The Bios comparison is one
pair against the remaining defined pairs, not evidence for a dataset cluster.
The published gate report states the actual evidence for and against each
hypothesis, with every declared association retained.

## Reproduction

From the project directory and qualified existing runtime:

```sh
uv run --no-sync python transfer_campaign.py freeze \
  --source-head COMMITTED_HEAD --output DURABLE_NEW_DIRECTORY
uv run --no-sync python transfer_campaign.py qualify \
  --plan PLAN_JSON --device DEVICE_INDEX --approved-plan-sha256 REVIEWED_PLAN_HASH
bash DURABLE_NEW_DIRECTORY/launchers/HOST-gpuINDEX.sh
uv run --no-sync python summarize_transfer.py --plan PLAN_JSON --output NEW_REPORT_DIRECTORY
uv run --no-sync python analyze_transfer_gates.py --plan PLAN_JSON \
  --transfer-summary NEW_REPORT_DIRECTORY/summary.json --output NEW_GATE_ANALYSIS_DIRECTORY
```

The generated plan and launchers contain concrete absolute paths and identities.
Launch only the reviewed frozen plan after occupancy and qualification checks.
