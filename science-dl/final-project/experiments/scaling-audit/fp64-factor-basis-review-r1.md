# Fresh 1.7B factor identity review

**DO NOT MERGE — original required CE verification remains failed.**
The new 84-factor basis passes the reviewed source, shape, precision, hash and
actual-model identity checks. Strict GPU launch review remains pending the new
bundle and exact command; no scientific acceptance is issued.

The auditor directly read all 84 checkpoint files and all corresponding original
weight tensors from the pinned snapshot, independently verifying file hashes,
source-weight hashes, factor-tensor hashes, full-rank shapes and finite FP32
storage. Every source digest also matches the old basis provenance. Every record
reports original orientation, CPU FP64 decomposition, unit spectrum scale,
eight threads and the reviewed preparation source hashes.

The maximum recorded FP32 reconstruction residual is
`3.86664510187984e-7`, below the unchanged `1e-5` guard. The maintained actual-model
CPU verification separately loaded the pinned architecture and checked all 84
factors against its original modules using the reviewed reconstruction validator.
It passed with 172,032 independent parameters, 84 cutoff parameters and 688,128
rank-one LoRA parameters. The auditor inspected that successful result and log;
no second model load or reconstruction pass was performed.

The new model identity is
`6ef72eeac4a9076632b5514259a5232d683325c292790950a2a4d2cee05bfd92`;
manifest SHA-256 is
`4b14ce20ec3c7afbbc4eb1dbca9bb14751c0290173095e8f2f00e2b8887c7fef`.
All nonfactor manifest fields are identical to the original, including model,
tokenizer, configuration, target order, source files and FP32/eager execution.
Preparation's separate preservation check reports all 84 old factor hashes
unchanged. The old manifest and failed-control evidence retain their identities.

The [machine evidence](fp64-factor-basis-review-r1.json) contains each target's
verified source/factor hashes, original/new recorded residuals, and CPU identity
result/log hashes. Shared evidence is under
`/millcreek/home/sunil/nyu-artifacts/science-dl/scaling/audit/review-v11/`.
The original CPU-build acceptance is in the
[launch review](fp64-preparation-launch-r1.md).

The next gate is one strict seven-form control run on this manifest, using the
same examples, scorers, encodings and criteria, with no CE-violation collection
flag. Root conditionally allocated B2 GPU1 and delegated exact review to the
auditor; acceptance of that command is still required before launch. This
identity result does not demonstrate passing model-output CE, training,
long-shape memory behavior, or 4B qualification.
