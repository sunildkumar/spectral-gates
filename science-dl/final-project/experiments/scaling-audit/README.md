# Independent scaling training review

**DO NOT MERGE — required verification failed.** Strict shared-base identity remains failed. The [completed scaling fit and transfer audit](final-scaling-audit-r1.md) records accepted native evidence for all 48 fits and the actual 4B 192-cell scoped transfer output. Strict shared-base identity remains **FAILED**; own-scope pairing does not waive that failure or authorize a merge. The machine-readable [final audit index](final-scaling-audit-r1.json) pins the actual evidence.

## Historical audit snapshots

The records below preserve the sequence and acceptance limits as they stood at each review. Pending pilot/full-fit counts and execution gates below are historical snapshots, not the current campaign state; consult the completed audit above for current results. Original failed flags and measurements remain unchanged.

**DO NOT MERGE — pilot results and downstream LR/full-fit review remain pending.** Both original
microbatch-1 CounterFact-independent jobs OOM in the masked-2048 LM-head forward,
before training. Those failures remain preserved in the
[actual failure review](qualification-OOM-r1.md). Root subsequently authorized
the separate bounded325/stress512 plans. All 24 cases now pass independent raw
review, including 72 fresh and 24 exact replay updates. The recommendation is
microbatch 2, accumulation 64, effective batch 128 for all three methods on both
GPU classes. Root's conditional gate for CPU final pilot freezing is satisfied;
the corrected final r2 plan also passes independent exact metadata,
membership, source/runtime and launcher review. Root authorized the exact
72-candidate pilot scope, and five B1 saved run inputs match it. Root resolved
the B2 approval block with new direct owner evidence; the unchanged launch was
approved and both B2 workers launched once. All seven launch records bind the
reviewed scripts/devices. Early full-selection journals and finite training
prefixes pass scoped review. Thirteen completed pilot candidates now pass full raw
review; 59 candidates and all final LR choices remain pending.
This does not establish masked-2048 training feasibility. See the
[complete verdict and comparison](qualification-all24-verdict-r1.md).

The fresh 1.7B `6ef72ee…` basis has
[accepted numerical controls](actual-strict-controls-r1.md) under unchanged
criteria. All seven forms, eight tasks and required raw checks pass. Its
immutable acceptance permitted CPU qualification-plan freezing. The subsequently
root-authorized bounded fit qualification is complete; broader campaign launch
remains gated on final plans and root review.

The old `0ce20df…` basis remains failed and unaccepted. Its
[original CE failure](dense-control-failure-r1.md) and
[complete diagnostic evidence](actual-diagnostic-collection-r3.md) remain intact.
The numerical fix computes full-rank SVD in FP64, stores/executes FP32 factors,
and uses a separately [verified basis identity](fp64-factor-basis-review-r1.md).
No original flag, factor or tolerance changed.

The earlier [bounded diagnostics](actual-diagnostics-review.md) retain their
gate-specific verdicts: all three 0.6B regression methods accepted, and 1.7B
short-shape numerical floor accepted with limitations. Larger-model qualification,
pilots and 48 full-fit reviews remain pending, not measured failures.

The [review requirements](review-requirements.md) predeclare correctness,
selection, precision and practical efficiency gates for tickets 027–032.
The auditor owns no training source changes or GPU allocations.

## Initial review

| Scope | Verdict | Expected / observed | Next action |
| --- | --- | --- | --- |
| Historical shared trainer | Accepted with limitation | 87 focused CPU checks passed at `305b231`; token-normalized accumulation, frozen state, selection and relocation/resume fixtures pass. These fixtures do not qualify actual larger models. | Review 027 regression and 028 actual evidence. |
| Cutoff coordinate convention | Accepted with limitation | `SpectralLinear` uses `sigmoid((c-i)/T)` for one-based absolute `i`; scaling `T`, initial `c` and bound `C` with rank preserves the fractional profile. Independent profile tests exercise initial and changed logits. | Check lead's production configuration and actual 0.6B regression. |
| Corrected loader/harness | Accepted for bounded diagnostic use | 14 focused CPU tests passed; original invalid-evidence probes reject; source seals and launch hashes match. | Preserve exact source identities for subsequent execution fixes. |
| Actual 0.6B regression | Accepted for sealed `b854bd5` | All three methods pass direct old/new and exact replay checks; counts reconstruct to 8 examples / 100 input / 14 target tokens each. | Review later source changes independently; this fixture is not full-training equivalence. |
| Actual 1.7B numerical floor | Accepted with stated limitations | Finite actual outputs/losses; CE discrepancy 3.21865e-5; frozen checks pass. Strict flags remain false and scientific acceptance remains pending. | Review all-eight-task prediction/init controls, then training/reload/long-shape qualification. |
| Prediction/fitting preflight on frozen CPU review copy | Accepted with stated limitations | 61 tests and 6 subtests pass; factor lifetime and tokenizer identity fixes are exercised; real eight-task bundle resolves to 174 continuations at the actual pinned tokenizer identity. | Preserve the reviewed source/fixture identities for actual execution. |
| Exact 1.7B prediction-control launch | Accepted with stated limitations | All 210 sealed files and declared inputs match; bundle is auditor-identical; bounded changes and 28-test production equivalence are verified. | The actual run stopped as required on the measured CE failure below. |
| Historical original-basis 1.7B prediction controls | Failed; original basis remains unaccepted | Dense/source CE differs by `1.0728836e-4` on `bios_profession:dev:46`; bound `<1e-4`. Complete collection also finds factorized/source CE difference `1.0347366e-4` on that row. | Preserve original criterion, false flags and factors; use only the separately accepted new basis for subsequent plan review. |
| Complete r3 diagnostic collection | Integrity checks pass; scientific acceptance false | All seven forms, 40 rows per form, numerical tensors, masks/counts and frozen state reviewed. Source-repeat and zero LoRA are exact; dense/factorized predictions match source. | Collection completion cannot lift the required CE failure or permit fitting/4B qualification. |
| Fresh higher-accuracy factor preparation | Completed once under the reviewed CPU plan | Eight focused CPU tests pass; full FP64 SVD then FP32 cast, source/factor hashes and unchanged guard verified. Separate output and basis manifest preserve old evidence. | Retain immutable factor artifacts and preparation provenance. |
| Fresh 84-factor basis | Source/factor/architecture identity passes | Direct source and factor hashes, shapes, finiteness and provenance verified; maintained actual-model CPU identity passes all 84 targets. Maximum recorded residual `3.87e-7`. | Retain the exact accepted basis identity. |
| Strict new-basis control launch | Completed once under the exact reviewed plan | All source/input hashes verify; bundle changes only model binding and derived identity; strict criteria, seven forms and tokenization retained. | Preserve the completed run and released lease. |
| Actual strict new-basis controls | Accepted with stated limits | All required raw checks pass; source-repeat/zero LoRA exact; maximum task-row CE effect `3.53e-5`. Raw strict-allclose flags retained; separate immutable basis-specific acceptance issued. | Lead may CPU-freeze plans; root reviews final plans/resources before GPU qualification. |
| Fit/recovery/shape recipe | Targeted source preflight passes with limits | New-basis binding, acceptance gate, all three methods, matched microbatches, portable replay and 297/2048 shape checks reviewed. Source/input/script hashes verify. | Final plan freezing waits for legitimate numerical acceptance; exact plans and GPU allocations require separate review. |
| Actual first GPU qualification jobs | Failed masked-2048 stress on both cards | Real 297-token forward/backward finite at 10.27 GB allocated; masked2048 OOM at LM head before training. Two measured failures; micro2/cutoff/LoRA unverified. | Preserve failures and failed leases; review bounded campaign-length audit and fresh plans before root-authorized retry. |
| Revised bounded campaign qualification | Source, complete length audit and four fresh plans pass review | All-role max325 includes generation/scorer choices; fitting max297; 512masked stress retains original objective and tokenizer2048/reject-truncation. Eleven focused tests pass. | Root owns failed-lease disposition and launch; independently review actual updates/shapes/replay/costs. |
| First completed bounded qualification pair | Pass for CounterFact-independent micro1 on both cards | Three updates plus one exact raw replay per card; all384examples/6545input/390answer counts and512masked checks pass. Update-only rates8.57/7.68ex/s; job wall970/1004s, dominated by unisolated setup/reload overhead. | Continue only the already approved queues; remaining methods/tasks/micro2 and broader campaign acceptance stay pending. |
| CounterFact micro1, all methods | Six cases pass raw review | Independent/cutoff/LoRA on both cards;18fresh+6exactreplay updates. LoRA A/B learning verifies. Phase peaks11.703/11.702/10.478GB; final counters alone can understate memory. | FEVER and micro2 remain pending; no comparative microbatch recommendation or pilot/fullfit release. See [coverage](counterfact-micro1-summary-r1.md). |
| FEVER-independent micro1 | Two cases pass raw review | Both cards,384examples/10622input/384answer tokens each, exact raw extended replay and512masked checks. Total reviewed qualification8/24cases; each micro1queue4/6. | FEVERcutoff/LoRA and micro2 remain pending; see [review](fever-independent-qualification-r1.md). |
| FEVER-cutoff micro1 | Two cases pass raw review | Both cards, all84cutoffs learn finitely; exact extended replay and512masked invariance. Reviewed10/24cases, each micro1queue5/6. | FEVERLoRA and micro2 pending; no final comparative choice. See [review](fever-cutoff-qualification-r1.md). |
| FEVER-LoRA micro1 | Two cases pass raw review; all12 micro1 cases reviewed | All84 A/B pairs learn; initial B zero and first-step A unchanged. All168 optimizer states and extended replay exact;297/512 raw invariance passes. | Micro2 comparisons pending; no pilot/full-fit release. See [review](fever-lora-qualification-r1.md). |
| First micro2 actual comparison | RTX4090 CounterFact independent passes | All21 checks/raw replay and2x297/512 invariance pass;18.366 vs7.677 update-only examples/s,15.684 vs11.703GB phase allocation. Total13/24 cases reviewed. | Three-step observation; remaining11 micro2 cases needed before global recommendation. See [comparison](micro2-first-case-review-r1.md). |
| Two more micro2 cases | RTX3090 independent and RTX4090 cutoff pass | Exact raw replay/learning/shape checks;15.420 and15.615 update-only examples/s, about15.68GB phase allocation. Full-window answer-token normalization preserved. Total15/24 cases. | Nine remaining cases and final recommendation pending. See [progress review](micro2-progress-review-r2.md). |
| CounterFact micro2 complete | RTX3090 cutoff and both LoRA cases also pass | All21/23 checks, raw replay/learning/profile and2x297/512 invariance pass. All12 CounterFact cases reviewed; total18/24 qualification cases. | Six FEVER micro2 cases and final recommendation pending. See [completion review](counterfact-micro2-completion-r1.md). |
| FEVER independent micro2 | Both cards pass | Raw replay,172032 finite changed logits,84 optimizer states and2x297/512 invariance verify. Update-only16.389/15.636 examples/s; phase allocation15.684GB. Total20/24 cases. | FEVER cutoff/LoRA pairs and final recommendation pending. See [review](fever-independent-micro2-review-r1.md). |
| FEVER cutoff pair and RTX4090 LoRA micro2 | Three more cases pass | Raw21/23 checks, learning, exact replay and2x297/512 invariance pass;23/24 cases reviewed at this stage. | Historical incremental evidence; see [review](fever-micro2-progress-r2.md). |
| All24 qualification and resource recommendation | Complete; every raw case passes | 72 fresh+24 exact replay updates; finite learning/shape/state checks pass. Recommend2/64/effective128 for all three methods on both3090/4090 classes; useful gains1.627–2.567x with measured phase memory fitting tested24GiB cards. | CPU final-freeze gate satisfied. Final canonical pilot plan/root review/live resource checks and GPU approval remain required. See [complete verdict](qualification-all24-verdict-r1.md). |
| Corrected final pilot r2 exact plan | Independent CPU review passes | Canonical4c51c9cc…, file6a3e99bf…; all72 RunConfigs/caps/diagnostic memberships/full-selection identities,203sourcefiles/runtime hashes,7UUIDs and launchers match. Assignments9/12/12/12/12/6/9; seventh entry uses existing guarded worker. | Root alone approves launch after exact-plan/live per-card/lease checks. Earlier final revision stays unlaunched. See [exact-plan review](final-pilot-plan-r2-review.md). |
| Pilot startup and B2 launch blocker | Five B1 actual inputs verify; no completed pilot acceptance | Complete saved plan/job/mode/device/config/caps/diagnostic scope match canonical4c51…. Root launch record and five script hashes bind startup; snapshot5running/67queued. | B2 automatic approval rejection records zero launches and missing trusted W&B export approval. No workaround/retry; root resolves authorization. See [startup review](pilot-startup-review-r1.md). |
| B2 resolution and early scientific evidence | All7 launches recorded; full-selection/logged-gradient prefixes pass | Root supplied new trusted owner evidence; unchanged B2 action approved/executed once. Full frozen selection identities/order/scorer arithmetic verify, including FEVER1962rows at0/18/35; observed losses/gradients/updates finite. | Prefix review is not completed-pilot acceptance. Final frozen/optimizer/exposure/replay checks and all72LR review remain pending. See [early evidence](pilot-early-evidence-r1.md). |
| First completed FEVER pilot pair | IndependentLR0.1 and LoRALR0.0001 pass | All19 pilot checks; each35fresh+1exactreplay,4480examples/124695input/4480answer tokens independently reconstructed. Full1962selection cadence0/18/35, FP32 finite learning/frozen/reload/optimizer/replay and32diagnostic labels pass;203sourcefiles match. | Coverage2/72; no LR choice or full-fit release. See [raw pair review](pilot-first-fever-pair-r1.md). |
| Incremental completed pilot batch2 | CFLoRA0.0001, FEVERindependent0.3 and FEVERLoRA0.0003 pass | All19 checks plus raw full-selection/exposure/frozen/optimizer/FP32/replay and32diagnostic labels pass. FEVERLoRA correctly selects/reloads18 aftertraining35. Prior2 retained by immutable hash; total5/72,174fresh+5replay. | 67 candidates and all LR choices pending. See [incremental review](pilot-incremental-batch-r2.md). |
| Incremental completed pilot batch3 | CFindependent0.1, CFcutoff0.1 and HotpotLoRA0.0001 pass | All19 checks/raw replay/FP32/frozen/exposure/full-selection and diagnostic masks pass. Hotpot first32 rows correctly use99 answer tokens. Prior5 retained; total8/72,282fresh+8replay. | 64 candidates and all LR choices pending. See [batch review](pilot-incremental-batch-r3.md). |
| Incremental completed pilot batch4 | FEVERLoRA0.001 and BiosGendercutoff0.1 pass | All19 checks/raw replay/full-selection/frozen/FP32/labels pass. BiosGender108fresh updates/13824examples/1444041inputtokens independently verify. Prior8 retained; total10/72,425fresh+10replay. | 62 candidates and all LR choices pending. See [latest review](pilot-incremental-batch-r4.md). |
| Incremental completed pilot batch5 | FEVERindependent1, CFindependent0.3 and CFLoRA0.0003 pass | All19 checks/raw replay/full-selection/exposure/frozen/FP32/diagnostic masks pass. Prior10 retained; total13/72,528fresh+13replay. | 59 candidates and all LR choices pending. See [latest review](pilot-incremental-batch-r5.md). |
| Unbound full-fit blueprint | CPU consistency passes; root accepted conditional first3 scope |24LRs/devices/outputs unset; FEVER first3 predeclared;867first3/8340full24 optimizer-operation ceilings. Full fitting diagnostics restored; no executable plan/queue. | Actualall72 review/LR binding/root first3 plan approval still required. Omit21deferred jobs and strip pilot diagnostic overrides; count short epoch windows. See [protocol review](fullfit-blueprint-review-r1.md). |
| CPU pilot protocol r3 | Identity/search/warmup/parameterization consistent | Original grids and warmup0 restored; all288preview configurations independently matched. Declare3069fresh+72replay work and disclose/configure fitting diagnostics. | Finish actual qualification and review final placement/cost/plan; no pilot execution approval. See [r3 review](pilot-protocol-r3-review.md); [r1 findings](pilot-proposal-review-r1.md) preserved. |
| Pilot freeze-input costs/scope | Corrected declarations pass; root approved pilot-only sampling scope | 3069 main+72 replay=3141 operations. Explicit first32 fitting diagnostics:6912 forward examples; all8 memberships independently matched. Full training and selection roles remain intact. | Bind all72 final jobs before canonical identity and review chosen placement/executable plan after all24 qualification cases. Separate root final-plan review before GPU. See [cost review](pilot-cost-scope-review-r1.md). |
| Fresh CPU4B factor preparation | Completed; preparation identity passes | All108rank2560 factor/source hashes/layouts verified; maintained CPU model verification and preservation evidence checked. New529d3e42basis; max residual4.01e-7. | Review separate strict GPU proposal; no4BGPU or scientific acceptance. See [basis review](fp64-4B-factor-basis-review-r1.md). |
| 4B strict zero-update proposal | Exact CPU review passes | Nine references, 210 source files, original-equivalent fixtures and unchanged seven-form command verify. Forecast24.696GB leaves1.061GB nominal headroom; actual feasibility unmeasured. | Root conditionally allocated one run, subject to028live prechecks. No training/campaign or scientific acceptance. See [plan review](4B-strict-plan-review-r1.md). |
| Fresh4B actual strict controls | All required original criteria pass; root reviewed basis-only acceptance | Seven forms,280rows,4numericalcases/108targets; source-repeat/zeroLoRA exact. Factorized/dense validrel9.554e-6<1e-5; allCE/prediction/state checks pass. Postrun210source/108factorhashes match; rawstrictfalse flags unchanged. | Short zero-update basis scope only. No4B training/campaign or long-shape approval. See [actual review](actual-4B-strict-controls-r1.md). |
| Scaling campaign state | Root-scoped pilots active;13/72 completed candidates reviewed | All24 bounded1.7B qualification cases and corrected r2 plan reviewed; all7 root launch records match. Thirteen completed candidates pass full raw review; unbound full-fit protocol reviewed without execution release. | Root plus029 review all72 results/LR ranking before fresh full fits; first full fit per method gates expansion/4B campaign. This audit authorizes no GPU execution. |

The baseline trainer computes each microbatch's summed answer-token CE divided
by the **whole optimizer window's** target count. It disables extra accumulation
scaling and records committed examples at optimizer boundaries. Selection ranks
primary score, then CE, then earliest step; its meaningful-gain anchor is
independent of CE. Checkpoint state includes selected/current adapters, portable
history, cumulative exposure, data cursor and score patience, alongside Trainer
optimizer/scheduler/RNG state. Passing CPU fixtures supports these paths without
establishing actual model convergence or throughput.

Baseline code still pins 0.6B loading, LoRA shapes and FP32 execution; these are
known extension points for 027 rather than defects in the completed historical
campaign. BF16 execution is not currently supported: model validation rejects it
and backbone digest uses NumPy conversion. A future precision path must qualify
all affected state, hashing and reload code, not only cast forward activations.

The [early code review](early-code-review.md) preserves concrete failures from
the original frozen snapshot. The [launch review](regression-launch-review.md)
records their independently verified correction in sealed source `b854bd5`.
Its scope is diagnostic launch readiness, not campaign acceptance.
The [execution/control review](execution-control-review.md) separates the proposed
1.7B numerical diagnostic from larger-model offload readiness, including retired
factor ownership across restore/reload and the lead's pending fix.
The [prediction-control preflight](prediction-control-preflight.md) verifies that
fix and tokenization/recovery paths on a frozen CPU-only copy, with real fixture
membership and encodings. Its code hashes are distinct from a future GPU launch
seal; no completed diagnostic is rerun by this review.
The [exact r2 launch review](prediction-control-launch-r2.md) completes that
source/command/input/output handoff for the 1.7B control-only job.
The [r3 recovery review](diagnostic-recovery-launch-r3.md) accepts only diagnostic
collection after the measured CE failure, with all original criteria preserved.
The [fit recipe preflight](fit-recipe-preflight-r1.md) reviews the existing
worker's next qualification stage; exact final plans and GPU resources remain
separate approval gates.

## CPU evidence

Runtime: existing `/tmp/ticket024-peft-test`, invoked read-only with
`uv run --no-sync`, `CUDA_VISIBLE_DEVICES=''`; no environment synchronization.
Temporary files and uv cache live on NFS under ignored `.build/scaling-audit/`.
Baseline command from repository root:

```sh
UV_CACHE_DIR="$PWD/.build/scaling-audit/uv-cache" \
TMPDIR="$PWD/.build/scaling-audit/tmp" \
UV_PROJECT_ENVIRONMENT=/tmp/ticket024-peft-test CUDA_VISIBLE_DEVICES='' \
uv run --no-sync --project science-dl/final-project python -m pytest \
  science-dl/final-project/tests/test_supervised_training.py \
  science-dl/final-project/tests/test_gate_training.py \
  science-dl/final-project/tests/test_lora.py \
  science-dl/final-project/tests/test_supervised_tasks.py \
  science-dl/final-project/tests/test_supervised_campaign.py \
  -q --basetemp "$PWD/.build/scaling-audit/pytest"
```

Observed: **87 passed in 156.23 seconds**. Retained raw logs are published under
`/millcreek/home/sunil/nyu-artifacts/science-dl/scaling/audit/`.

The independent cutoff test initially demanded bitwise-equal FP64 gradient
reductions across rank 8/16. Gates matched bitwise; two gradients differed by
`4.44e-16` and `6.66e-16` because the backward reductions have different shapes.
The original failed output is retained as `profile-tests-initial.log`. This is
accepted ordinary roundoff, not a scientific gate failure: the final test keeps
bitwise profile equality and uses `rtol=atol=1e-14` only for gradient comparison.
No production tolerance changed. Small synthetic ranks test the coordinate
identity without allocating full model factors.
Final independent profile result: **5 passed in 5.09 seconds** using
`python -m pytest science-dl/final-project/tests/test_scaling_audit.py -q`
with the same read-only runtime. Package versions and raw log hashes are in
[cpu-evidence.json](cpu-evidence.json).

## Remaining campaign coverage

All 48 new full fits remain pending in [coverage.jsonl](coverage.jsonl).
No model, task or method has received a
launch, first-fit or final-coverage acceptance verdict. Future records must
identify actual evidence and limitations separately for each run.
