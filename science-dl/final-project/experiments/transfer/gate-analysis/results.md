# Descriptive comparison of learned gate changes

The complete three-family transfer grid passed its audit before this analysis. Only independent and cutoff gates share the original spectral coordinates; LoRA is included in the behavioral comparison. The four predeclared hypotheses give mixed descriptive results.

| Family | Bios pattern distance | Other-pair median | Bios distance rank |
|---|---:|---:|---:|
| Independent | 1.30758 | 1.34201 | 2 / 21 |
| Cutoff | 1.26489 | 1.22072 | 14 / 21 |

The Bios pair is relatively close for independent gates, supporting the declared similarity direction within that family. Cutoffs do not support that direction. There is only one Bios pair, and the two source fitting pools share biography inputs; this does not establish a dataset-domain cluster. Independent Bios transfer is negative in both directions despite pattern similarity: Gender → Profession −0.05651 and Profession → Gender −0.15333 relative to initialization. Their paired intervals exclude zero in this fixed-checkpoint assessment.

Independent changes are diffuse: the seven nonzero models span 23.24–27.58 entropy-effective layers out of 28, 2.99–3.00 projections out of 3, and 3.89–4.00 rank quartiles out of 4. Cutoff changes are more concentrated, spanning 8.33–13.96 effective layers, 2.53–2.99 projections and 1.60–3.29 quartiles. These profiles oppose strong concentration for independent gates and support descriptive concentration for cutoffs. Cutoff tail-rank concentration is partly imposed by its prefix-cutoff parameterization; initialization-centering does not remove family geometry. It is not independent evidence of semantic localization.

Change magnitude and change pattern give different orderings. Across the same 21 nonzero task pairs, raw-versus-normalized distance Spearman agreement is −0.304 for independent gates and +0.352 for cutoffs. Nonzero change RMS ranges from 0.05194 to 0.26190 (independent) and 0.19556 to 0.33604 (cutoff). Normalization therefore matters in this comparison; a raw distance should not be read as pattern difference alone.

Behavioral association is also family-dependent. Normalized distance versus mean bidirectional learned transfer has Pearson/Spearman −0.128/−0.003 for independent gates and −0.475/−0.526 for cutoffs, on 21 nonzero pairs. This provides little evidence for that association in independent gates and a descriptive negative association in cutoffs. All six declared distance/outcome views, including null associations and transfer asymmetry, remain in `summary.json`. Raw/magnitude views include 28 pairs; normalized views exclude the seven pairs involving the no-op. Those are different pair sets. No independence p-values are computed because pairs share tasks.

![Pairwise raw and magnitude-normalized gate distances](distances.png)

![Fractions of squared gate change by layer, projection and rank quartile](profiles.png)

Distances give equal weight to every original component: 84 matrices × 1,024 coordinates. All matrices have equal rank, so layer and projection dimensions are balanced. There is no singular-value, activation or output-sensitivity weighting. Gate outputs reproduce the saved FP32 sigmoid/bounded-cutoff formulas, then use float64 descriptive arithmetic.

Changes are centered on each family's shared initialization. Raw pairwise RMSE equals centered pairwise RMSE because that initialization is common. Pattern vectors divide centered changes by their RMS, without additional mean centering. Both TruthfulQA checkpoints retain step zero: their RMS is zero and their normalized directions, energy fractions and effective-unit counts are undefined, shown in gray.

Profiles partition squared changes among 28 layers, three MLP projections and four contiguous quartiles in original spectral-rank order. Entropy-effective counts have uniform references 28, 3 and 4. Each profile panel has its own color scale; numerical effective counts, rather than color alone, support the concentration comparison.

The analysis uses one selected seed per task/family, with heterogeneous prompts, objectives, fitting examples, hyperparameters and optimization paths. Neither gate distance nor these correlations identify a component's semantic function, a causal mechanism or seed robustness. No checkpoint selection, tuning, clustering, embedding study or new model evaluation followed the analysis.

`profiles.jsonl` retains all 16 magnitudes and concentration profiles; `pairs.jsonl` retains all 56 distances, both transfer directions and their paired intervals. `summary.json` retains every declared association and source reference. All 816 plotted entries and undefined masks match these numeric archives; both figures were visually inspected.
