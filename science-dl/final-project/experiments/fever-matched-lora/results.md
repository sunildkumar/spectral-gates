# Parameter-matched LoRA results on FEVER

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

## Evidence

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
