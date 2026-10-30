# Complete 1.7B diagnostic control review

**DO NOT MERGE — required verification failed.** The complete seven-form
collection preserves the required `<1e-4` per-row CE failure on
`bios_profession:dev:46`. Both dense SVD and all-open factorized execution
exceed the bound. Collection integrity passes; `accepted_roundoff=false`
and aggregate candidate acceptance remains false.

| Form | Correct-answer CE on the failed row | Difference from source | Required CE result |
| --- | ---: | ---: | --- |
| Source | 6.103207111358643 | 0 | Reference |
| Dense SVD | 6.103314399719238 | 0.00010728836059570312 | Failed |
| Factorized open | 6.103310585021973 | 0.00010347366333007812 | Failed |

The answer has one token. Each reconstructed form has exactly one failing row
among 40 fixed scored rows across eight tasks. All 40 predictions match source
for both forms; maximum primary-score differences are respectively
`9.108989276473967e-6` and `6.15076631101108e-6`. These passing checks do not
waive the failed CE criterion. Factorized versus dense passes the original
candidate checks; maximum per-row CE difference is `4.1961669921875e-5`.

The auditor read every archived numerical tensor on CPU, verified finiteness,
fixed inputs/labels/masks/answer counts and all 84 layer captures for each of four
numerical cases, checked archive hashes, and independently reconstructed scorer
arithmetic from all 280 task rows. Runtime token-audit bytes match the frozen
fixture. Source-repeat and zero-initialized LoRA match source exactly in complete
captured tensors, raw rows and task metrics. Source, source-repeat and dense
task-row archives also match the original failed run byte for byte.

All seven forms report unchanged installed frozen weights, adapters, restored
source backbone and original CPU factors; execution tensors return to CPU, with
zero gradients and optimizer steps. Trainable parameter counts are 172,032 for
each independent spectral form, 84 for cutoff and 688,128 for LoRA. Peak allocated
GPU memory is 8,520,845,824 bytes and peak reserved memory is 9,200,205,824 bytes.
These short-shape forward measurements do not qualify training or longer shapes.

Both near-open forms produce finite intentional initialization effects, including
changed predictions. Their deviations are recorded separately from reconstruction
identity requirements. They do not constitute additional failed identity tests,
and their presence does not establish useful training behavior.

The [sealed launch review](diagnostic-recovery-launch-r3.md) identifies the exact
210-file source, command and input manifests. Raw evidence is
`/millcreek/home/sunil/nyu-artifacts/science-dl/scaling/preparation/1.7B/prediction-controls-4090-r2-diagnostic/`.
The completed `controls.json` SHA-256 is
`2df6ea07db13aa563e48f1f79c1ee9ea96af1d96f8d58becd299cdfd3f895707`.
The [machine review](actual-diagnostic-collection-r3.json) retains original
comparison flags, per-form evidence hashes and all observed CE effects.
The independent reader and its successful output are retained under
`/millcreek/home/sunil/nyu-artifacts/science-dl/scaling/audit/review-v9/`.

No threshold, basis or factor artifact changed, and no scientific acceptance
artifact is issued. The earlier single-matrix CPU diagnosis does not isolate
the cause of this Bios row's discrepancy. Numerical diagnosis remains with
preparation; fitting, 4B qualification and all 48 full-fit reviews remain pending.
