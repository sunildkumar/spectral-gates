# Joint learning in two frozen matrices

Jointly fitted independent gates reach **843/2631 validation answers correct
(32.04%)**, versus **819 (31.13%)** for the unchanged separately learned pair.
Joint cutoffs reach **566 (21.51%)**, versus **553 (21.02%)**. Both improve
validation CE and accuracy over their respective compositions and single fits.
Cutoff accuracy remains below the original LASER winner's **571 (21.70%)**.

Validation is excluded from gate fitting but belongs to the historical LASER
matrix-selection pool. These are descriptive comparisons on a reused partition,
with one initialization/training/shuffle configuration, not three replications
or an untouched confirmation. The reserved final test remains unscored.

## Matched comparison

All rows use the same 2,631 validation prompts and 2,640 answer tokens. The LASER
reference is zero-based **layer 27 `up_proj` retaining 80% of singular components**
(hard rank 819 of 1024). Learned targets are layer 26 `down_proj` and layer 27
`up_proj`; CE is nats per answer token. Historical scores are reused only after
exact scientific-metadata compatibility checks.

| Intervention | Independent CE ↓ | Independent correct (accuracy) ↑ | Cutoff CE ↓ | Cutoff correct (accuracy) ↑ |
|---|---:|---:|---:|---:|
| Base | 6.573466 | 480 (18.24%) | 6.573466 | 480 (18.24%) |
| LASER reference | 6.543387 | 571 (21.70%) | 6.543387 | 571 (21.70%) |
| Separately fitted layer 26 | 5.571027 | 681 (25.88%) | 6.275024 | 501 (19.04%) |
| Separately fitted layer 27 | 5.184619 | 729 (27.71%) | 6.529860 | 523 (19.88%) |
| Unchanged separately fitted pair | 4.690580 | 819 (31.13%) | 6.118779 | 553 (21.02%) |
| Jointly fitted pair | **4.441896** | **843 (32.04%)** | **6.101397** | **566 (21.51%)** |

Joint independent gates gain 24 answers (+0.91 percentage points) and reduce CE
by 0.248684 against the composition. Joint cutoffs gain 13 answers (+0.49 points)
and reduce CE by 0.017382. Loss and accuracy remain separate outcomes.

![Validation CE and accuracy against each reference](comparison.png)

[Exact fitting/validation scores, deltas and reuse checks](comparison.json) ·
[Original composition](../composition/README.md)

## Fitting and convergence

The existing configurable full-fitting runner trains both gates in every
optimizer update. Both targets use their saved original frozen factors and
standard initialization: independent gates 0.9, or cutoff 922.5 with temperature 32.
The pinned Qwen3-0.6B Base, all 10,518 fitting prompts, answer-only CE, Adam LR 0.3,
cosine schedule and seed roles follow the [recorded protocol](PROTOCOL.md).

Independent fitting CE falls from 6.636892230 to 4.211052151, selecting and
finishing at step 1000. About 98% of the reduction occurs in the first 100 updates.
The final 100 updates gain only 0.000017451; the final 300 gain 0.000457345.
The raw stop reason is therefore `update_budget`, since the latter exceeds the
declared 0.0001 plateau threshold. No extension is run: late improvement is tiny
and the cosine schedule has decayed. This does not establish a global optimum.

Cutoff fitting CE falls from 5.959876305 to 5.875369193, selecting and stopping at
step 600. Best CE improves by only 0.000006770 across the last three measurement
intervals, triggering the original plateau rule. Both selected checkpoints
reproduce their fitting CE exactly after reload. Validation is measured after
selection and makes no fitting decision.

![Full curves and separate late-stage scales](learning.png)

Initial, selected and final gate profiles retain every component in its original
order. Selected and final checkpoints coincide in both runs, so their curves
overlap. Joint cutoffs are 674.061890 at layer 26 and 978.410034 at layer 27; these
are continuous gate locations, not hard retained ranks. Soft gate mass does not
establish reduced algebraic rank or semantic component identities.

![All ordered component values and smooth cutoffs](gate-profiles.png)

## Conditional usefulness and gate displacement

Opening the other target without retraining gives independent validation
accuracies of 22.69% for layer 26 alone and 26.95% for layer 27 alone, both below
their separately fitted counterparts. Their jointly fitted pair nevertheless
outperforms the separately fitted pair. This supports usefulness conditional
on the other intervention in this checkpoint and task.

Jointly learned cutoffs alone reach 19.16% and 19.99%, respectively. Restoring the
other original dense matrix gives identical accuracies to opening its factorized
gates for all four standalone interventions; validation CE differs by at most
0.000004975. The numerical floor is retained separately from actual dense
restoration, rather than calling an all-open factorized matrix the original.

![Each jointly learned intervention alone, with the other open or original dense](conditional.png)

The requested RMSE compares fitting-selected joint and previously fixed
fitting-selected single checkpoints, using effective sigmoid **gate values**.
Factors and component order are tensor-identical. The reduction uses float64;
no logit-distance or additional similarity metric is substituted.

| Formulation | Layer 26 `down_proj` gate RMSE | Layer 27 `up_proj` gate RMSE |
|---|---:|---:|
| Independent | 0.446531 | 0.400032 |
| Cutoff | 0.310137 | 0.072971 |

[Exact RMSE definition, checkpoint hashes and factor identities](gate-rmse.json).
Gate displacement in one saved basis does not identify semantic features.

## Verification, exposure and compute

All 46 scientific checks pass per formulation: both targets receive finite
gradients and updates, optimizer membership is exactly the declared gates,
factors/bias/backbone remain frozen, fitting coverage is complete, and
initial/selected/final and resumable checkpoints preserve both targets.
All 1000/600 updates have nonzero gradients and updates at each target; individual
zero-gradient steps are allowed by the implementation and covered by CPU tests.
Fresh-process replays reproduce every validation completion and correctness
decision, with exact answer NLLs.

Source repeat is exact. Raw strict flags remain failed on 72/72 source/dense and
source/factorized valid-token comparisons and 14/72 factorized/dense comparisons.
Maximum relative discrepancy is 2.83103e-5; maximum diagnostic answer-CE change
is 2.76566e-5, with all 24 greedy completions unchanged. These documented controls
pass the existing roundoff policy. The identical raw case archive is shared by
both formulations; their separate persistent source files and hashes remain.

| Formulation | Two selected single fits: updates / examples | Joint fit: updates / examples | Joint input / answer tokens |
|---|---:|---:|---:|
| Independent | 2000 / 253456 | 1000 / 126728 | 2144749 / 128463 |
| Cutoff | 700 / 88752 | 600 / 76058 | 1287282 / 77098 |

The shared Trainer timer through the final optimizer callback measures
2147.16 seconds for the two independent single fits versus 1102.79 for the joint
fit; cutoff times are 746.56 versus 669.27 seconds. These include earlier fitting
measurements and exclude final measurement/reload/scoring and numerical setup.
Equal updates do not imply equal total compute.

The selected-path cumulative training exposures, including both singles and the
joint fit, are 380184 independent examples and 164810 cutoff examples. Earlier
exploratory fits and LASER search are excluded from these totals. Detailed
[costs and exposure](costs.json) distinguish training,11/7 complete fitting
measurement passes plus selected-CE replay, five fitting/validation scoring
pairs per formulation, fresh validation replays, and prior composition scoring.
The new runs and replays sum to 4921.36 seconds (82.02 minutes) of GPU-process wall
time; jobs overlap, and this is not elapsed concurrent wall time or CUDA kernel
time. Each fit peaks near 4.10 GiB allocated and 9.44 GiB reserved by PyTorch.

W&B verifies all uploaded updates, fitting measurements, complete 2048-row
initial/selected/final tables, validation summaries and report-file checksums:
[independent run](https://forge.coreweave.com/wandb/sunildkumar-nyu/qwen-spectral-gates/runs/tx40bqu3)
and [cutoff run](https://forge.coreweave.com/wandb/sunildkumar-nyu/qwen-spectral-gates/runs/y7sy4gxb).
An initial checker incorrectly counted null API history rows as fitting
measurements. All 18 actual CE samples match local values exactly; the
[diagnostic and original failed-check provenance](tracking-history-diagnostic.json)
are retained. The corrected checker keeps the original completeness and
numerical criteria and rejects missing real measurements.
Final verification uses the public history query and requires every expected
update and fitting point; a direct storage-reader outage is also preserved in
the diagnostic.

Whitespace-only archive compaction reduces the four run/reload reports from
4,580 to 1,476 lines, removing 3,104 lines of repeated formatting. Parsed values,
component order and precision are unchanged. Original byte hashes, new archive
hashes and sorted-key compact-JSON parsed-data digests remain distinct.

[Scientific verification](verification.json) ·
[Independent checks](independent-assessment.json) ·
[Cutoff checks](cutoff-assessment.json) ·
[Raw fidelity flags](fidelity.json) ·
[W&B verification](tracking-verification.json) ·
[Lossless archive hashes](archive-fidelity.json) ·
[Validation](validation.json) · [Artifacts and source snapshots](artifacts.json)

Large artifacts remain under
`/millcreek/home/sunil/nyu-artifacts/science-dl/ticket015`.
Historical executed-source snapshots retain their original hashes; the updated
shared code and new reporting/reload sources are identified separately.
