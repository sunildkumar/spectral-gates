# Parameter-matched LoRA results on FEVER

## Four-epoch cap and validation-based early stopping

Rank-1 LoRA across three random 21-projection placements averaged **79.19%**
assessment accuracy, **0.68 percentage points** above the independent gates
at **78.51%**. Both used 86,016 trainable parameters. Two placements were
above the gates and one tied the gates on aggregate. Full-coverage rank-1
LoRA scored **78.97%** with 344,064 trainable parameters.

| Arm | Trainable parameters | Final update | Selected update | Validation accuracy | Assessment accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent gates | 86,016 | 136 | 85 | 79.06% | 78.51% |
| Rank-1 LoRA, placement 4101 | 86,016 | 268 | 255 | 80.47% | 79.43% |
| Rank-1 LoRA, placement 4102 | 86,016 | 221 | 187 | 80.28% | 79.63% |
| Rank-1 LoRA, placement 4103 | 86,016 | 136 | 102 | 78.95% | 78.51% |
| Rank-1 LoRA, all 84 projections | 344,064 | 119 | 68 | 79.82% | 78.97% |

All arms shared the FEVER fitting split, shuffle seed, and stopping rule.
They saw different numbers of examples when they stopped at different updates.
We measured validation at initialization, every 17 updates, and at the final update. After half an epoch of grace, we stopped if no accuracy
gain strictly greater than 0.1 percentage points over the patience anchor
occurred for 0.75 epochs. Placement 4101 reached the four-epoch cap.
The other four stopped on validation accuracy. Checkpoint selection used
validation accuracy, breaking ties by lower validation cross-entropy
and then earlier update. Assessment used the 1,964 examples excluded from
fitting and selection in this comparison, which were also used in earlier reports.

The same-parameter comparison gives the gates coverage of all 84 MLP
projections and each matched LoRA placement coverage of 21. The three draws
hold the training seed fixed. The direction of the average difference
reverses relative to the 200-update runs below.

| Placement | Difference vs gates (pp, 95% interval) | Difference vs all-projection LoRA (pp, 95% interval) |
| ---: | ---: | ---: |
| 4101 | +0.92 [−0.36, +2.29] | +0.46 [−0.51, +1.43] |
| 4102 | +1.12 [−0.25, +2.55] | +0.66 [−0.36, +1.68] |
| 4103 | 0.00 [−1.43, +1.48] | −0.46 [−1.22, +0.36] |

All six intervals include zero. We resampled the same 1,964 assessment groups
in 2,000 paired bootstrap draws. The intervals describe assessment variation
for each fitted checkpoint. The LoRA assessment range of 78.51%–79.63%
describes the three placements at a single training seed.

[Full-precision results](early-stop-results.json) retain the fit hashes,
placement lists and paired differences. The immutable GPU source is
`050d6f0`. The raw summary SHA-256 is
`4e348cdce2e9515589e1941459bb8d85aeaeb2da6b3177bdb4b919e1f7854cc1`.
All five runs passed frozen-weight, target and optimizer membership, finite
update, exposure-order, checkpoint selection and reload checks. Independent
CPU replay verified the validation history, stop and selection decisions,
per-step FLOP sums, and every assessment score from the saved rows. The
paired CPU summary reproduced byte for byte.
The runs took 2.31 device-hours in total from the start of the Trainer
through final assessment, excluding model and factor setup.

## Historical fixed 200-update comparison

Across three random placements with **86,016 trainable parameters** each, rank-1
LoRA averaged **79.02%** assessment accuracy (range 78.82%–79.38%).
The independent gate with the same trainable parameter count scored
**80.24%**, and rank-1 LoRA across all 84 matrices scored **81.16%**
with 344,064 trainable parameters.

| Placement seed | Selected update | Validation accuracy | Assessment accuracy | Δ vs independent gate (pp, 95% interval) | Δ vs full rank-1 LoRA (pp, 95% interval) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4101 | 175 | 79.94% | 78.82% | -1.43 [-2.80, +0.05] | -2.34 [-3.46, -1.17] |
| 4102 | 175 | 79.17% | 78.87% | -1.37 [-2.75, +0.05] | -2.29 [-3.41, -1.12] |
| 4103 | 200 | 79.90% | 79.38% | -0.87 [-2.19, +0.46] | -1.78 [-2.75, -0.71] |

The mean assessment difference was **-1.22 percentage points**
against independent gates and **-2.14 points** against full
rank-1 LoRA. Intervals pair the scores on the same 1,964 assessment groups.
All three intervals against the independent gate include zero. Each interval
against full rank-1 LoRA is below zero. The intervals describe variation
across assessment groups for each fitted checkpoint.
The observed range describes three random placements at one training seed.

The parameter budget is matched for gates and 21-matrix LoRA. Their coverage
differs: independent gates adapt all 84 matrices, and each random LoRA arm
adapts 21. The runs address this specific joint choice of method and placement
on FEVER at 0.6B.

### Fixed-budget evidence

Each placement completed 200 updates with the same ordered 25,458 fitting
examples and 708,343 input tokens as the two Ticket 039 references. The three
placements used the same validation schedule, selected the observed best
checkpoint under the declared rule, and passed the exact target, optimizer
membership, finite update, frozen state, and selected reload checks. The
original Ticket 039 assessment accuracies were reproduced exactly from
the pinned selected checkpoints to obtain the paired per-example scores.
The absolute replay differences in assessment cross-entropy were below
2.5 × 10⁻⁷.

[Results and SHA-256 evidence](results.json) retain full precision, literal
placements, reference checkpoint identities, per-run FLOPs and calculated
intervals. The original frozen summary SHA-256 is
`4f7cc770c6d16bca0880ee2b4fcea847874fe511fe113ea5fae952b7a14d7b00`. See the [protocol and commands](README.md)
and the [FEVER compute comparison](https://github.com/sunildkumar/nyu/pull/142)
for the split, scorer, and prior assessment exposure.
