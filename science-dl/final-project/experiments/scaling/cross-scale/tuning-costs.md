# Known pilot and fitting-qualification costs

These are recorded native driver intervals from known plan-declared reports, including incomplete attempts. They are a measured partial sum, not whole-campaign, allocated-device or GPU-kernel hours. Distinct report paths count once across cohort/method/resource declarations; optimizer windows overlap driver elapsed and are not added to it.

| Size | Stage | Native reports | Completed | Incomplete/failed | Completed driver s | Incomplete/failed driver s | Known partial driver s |
|---|---|---:|---:|---:|---:|---:|---:|
| 1.7B | pilot | 24 | 24 | 0 | 76245.706589 | 0.000000 | 76245.706589 |
| 1.7B | fit_qualification | 26 | 24 | 2 | 18410.378162 | 635.925014 | 19046.303175 |
| 4B | pilot | 9 | 9 | 0 | 47541.627882 | 0.000000 | 47541.627882 |
| 4B | fit_qualification | 8 | 8 | 0 | 13751.639238 | 0.000000 | 13751.639238 |

| Size | Stage | Method | Reports | Completed | Incomplete/failed | Known partial driver s |
|---|---|---|---:|---:|---:|---:|
| 1.7B | pilot | independent | 6 | 6 | 0 | 15658.114975 |
| 1.7B | pilot | cutoff | 7 | 7 | 0 | 28951.853202 |
| 1.7B | pilot | lora | 11 | 11 | 0 | 31635.738413 |
| 1.7B | fit_qualification | independent | 10 | 8 | 2 | 8225.405224 |
| 1.7B | fit_qualification | cutoff | 8 | 8 | 0 | 7648.851300 |
| 1.7B | fit_qualification | lora | 8 | 8 | 0 | 3172.046651 |
| 4B | pilot | independent | 3 | 3 | 0 | 16616.948109 |
| 4B | pilot | cutoff | 3 | 3 | 0 | 18770.082087 |
| 4B | pilot | lora | 3 | 3 | 0 | 12154.597687 |
| 4B | fit_qualification | independent | 2 | 2 | 0 | 4717.566876 |
| 4B | fit_qualification | cutoff | 3 | 3 | 0 | 6989.389521 |
| 4B | fit_qualification | lora | 3 | 3 | 0 | 2044.682841 |

The1.7B pilot total reproduces the established24-report disposition: 9CounterFact candidates and15 other observed candidates retained as descriptive crosschecks; 48 unstarted candidates were omitted under the owner revision. Unequal partial tuning exposure remains explicit. The4B completed grid has9CounterFact candidates,3permethod. These are separate from the24fresh full fits per size and transfer qualifications.

The fitting-qualification ledger retains26 reports for1.7B (24completed and2incomplete) and8completed4B reports across the enumerated hardware/resource variants. The two incomplete1.7B attempts retain their raw status/checks/errors and635.9250137791969 combined recorded seconds; cost inclusion grants no scientific PASS. A zero failed-report subtotal means none recorded in that scoped group, not absence of unrecorded failures. Missing native reports, prelaunch/import failures and unknown durations are not zero-cost successes.

tuning-costs.jsonl contains all67 exact report references and scalar cost/status records; tuning-costs.json binds the full known-plan ledger and exclusions. Fullfits, failed-fit replacements and linked corrective intervals stay separately scoped in cost-scope.json; transfer qualification, factor preparation, bridge/proof work and inherited costs are not silently folded into the tuning subtotal. No whole-project cost, pure kernel time, causal hardware speed comparison or allocated GPU hours is inferred.
