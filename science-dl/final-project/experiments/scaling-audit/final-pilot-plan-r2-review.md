# Corrected final r2 pilot plan: exact review passes

Independent CPU review passes for `pilots/1.7B-r3-final-r2/plan.json` only. Canonical identity: `4c51c9cc7f4589a7f3ea390c00eb8b1c12fb2f7389f25782b7aba7fe89dcbce3`. File SHA256: `6a3e99bf25903ea164f0d8342898dad74c882fa4deee8e736c55146c8e950dd7`. The earlier `1.7B-r3-final` remains an immutable unlaunched revision and must not be used.

All 72 RunConfigs were independently reconstructed from the eight fitting roles and approved ExposurePolicy. Rates, warmup 0, cosine, seeds 11/13/17, Adam settings, microbatch 2, accumulation 64, effective batch 128, evaluation batch 1 and floor-based half-epoch ceilings match. Every job binds the 24-case qualification review, approved initialization, 32-row diagnostic limit and independently reconstructed diagnostic membership. Full selection identities and complete row counts match the frozen protocol; no qualification subset or assessment role is substituted.

The ledger remains 3,069 main updates plus 72 portable replay updates, totaling 3,141 optimizer operations. Three first-32-row fitting scans per candidate total 6,912 diagnostic forward-example evaluations. Full selection/scorer and setup costs remain separate. Fresh output directories are absent; all 72 queue entries were pristine at review.

All referenced dossier/plan files and all 203 sealed source files match. Installed package versions and all five PEFT source hashes match the recorded existing runtime. PEFT resolves from the execution environment, while Torch resolves from the recorded core environment; neither environment was changed. The accepted 1.7B basis, FP32/eager execution, CPU gate originals, supported 325/stress 512 lengths and tokenizer maximum 2048 remain fixed.

| Worker | Host / physical index | Candidates |
| --- | --- | ---: |
| 0 | bumbershoot1 / 0 | 9 |
| 1 | bumbershoot1 / 1 | 12 |
| 2 | bumbershoot1 / 2 | 12 |
| 3 | bumbershoot1 / 3 | 12 |
| 4 | bumbershoot1 / 4 | 12 |
| 5 | bumbershoot2 / 0 | 6 |
| 6 | bumbershoot2 / 1 | 9 |

All seven exact owner-pool UUIDs, execution-input groups, static balancing assignments, job devices and worker counts match. Each task/method's three rates stay on one device. Balancing uses an explicitly rough setup/training proxy and excludes unmeasured selection cost; it is not a throughput guarantee or allocation.

Every launcher passes syntax and exact argument checks, including canonical approval, host, runtime/source, PATH, deterministic settings, approved online scalar/config tracking and credential-loader path. Launchers were read and syntax-checked, never executed; credential contents were never read. Workers 0–5 use the existing CLI. Worker 6 calls the same existing worker function directly, avoiding the CLI's six-device index limit while retaining canonical approval, sealed snapshot, host, UUID lock, queue and child guards. Existing execution obtains device lease/hardware checks and stops on failure without automatic retry.

This is a passing independent exact-plan review for root's launch decision, not GPU authorization. Root still owns approval of this exact r2 artifact, live physical HOST+UUID occupancy/free-memory/runtime admission and campaign leases. The e2e UUID needs explicit disposition of its separate 4B-control allocation before a pilot lease. B1 launch must use root's trusted Mac SSH route. No old revision, full fit, 4B campaign or autonomous dispatch is approved by this audit.

[Machine evidence](final-pilot-plan-r2-review.json), reader and log: shared `scaling/audit/review-v38/`.
