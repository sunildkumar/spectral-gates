# Corrected pilot r3 cost and diagnostic scope

The concrete freeze-input bundle passes CPU review. It retains authoritative r3 grids, warmup0 and the already reviewed training protocol. All four referenced hashes and canonical bundle identity verify; all eight first32-fitting-row memberships were independently reconstructed from the fitting contract.

The declared ceiling is 3,069 main optimizer updates plus 72 portable-replay updates: 3,141 total optimizer operations. The half-epoch bound applies to each fresh training trajectory; replay is additional verification work. Explicit `fitting_diagnostic_limit=32` reduces the three initial/final/selected fitting-CE scans to 6,912 forward-example evaluations across 72 candidates, compared with 2,384,100 under default full-fitting scans. These counts exclude selection/scorer work, smoke checks and setup; they make no wall-time saving claim.

The existing worker slices only `diagnostic_rows` for these scans. The training sampler retains the fitting role, full selection validation still controls ranking, and finite-learning checks remain required. The resulting fitting CE is a first32-row diagnostic, not a full-role estimate. No later full-fit reporting requirement changes.

This resolves the earlier pilot cost/scope findings at the proposed-input level. Before execution, all 72 final jobs must explicitly bind the limit and reviewed memberships before canonical identity, retain rates/warmup/seeds/effective128/half-epoch bounds, choose one qualified placement/microbatch, and receive exact-plan review and root launch approval. Four resource previews are alternatives. Micro2 comparisons and the final executable plan remain pending; this review authorizes no GPU pilot.

[Machine evidence](pilot-cost-scope-review-r1.json), reader: shared `scaling/audit/review-v30/`. Prior r1 and r3 reviews remain historical evidence.
