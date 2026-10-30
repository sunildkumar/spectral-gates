# CPU 4B factor preparation verdict

**DO NOT MERGE — actual 1.7B GPU shape qualification failed.**
That separate failure does not revoke numerical acceptance of the new 1.7B basis
or root's conditional CPU-only 4B preparation delegation.

**Accepted: 028 may launch this one exact CPU build after live input/resource
checks**, with no automatic retry:

```sh
bash /millcreek/home/sunil/nyu-artifacts/science-dl/scaling/preparation/fp64-4B-preparation-review-r1/run-cpu.sh
```

Plan SHA-256:
`c77968789174cb892d72af914e42f1734aa6d7c91f30fe9caac60183bcc19390`.
Script SHA-256:
`810eddd91c254bd2fce9ad4d64e722894bfc5a5d5912b5687425a4a9e146e514`.
All 210 sealed source hashes verify against the same source accepted for 1.7B;
no implementation or test change requires another suite or probe. Prerequisite
acceptance and independent actual-control review hashes verify.

Metadata/download files are byte-identical to the pinned original 4B records.
They bind Qwen3-4B-Base revision
`906bfd4b4dc7f14ee4320094d8b41684abff8539`, all 108 MLP matrices at rank 2560,
and the existing weight snapshot without copying weights. Original orientation,
unit scale, full-rank CPU FP64 SVD, FP32 factor storage and the unchanged `1e-5`
guard remain explicit.

The fresh root has no factors, model manifest or console output at review.
The command hides CUDA, sets eight threads and uses the existing uv runtime
with `--no-sync` and NFS cache/temp paths. Shell guards prevent factor/manifest
reuse and console overwrite. The declared serialized-factor estimate
14,271,780,583 bytes conservatively exceeds tensor storage plus 5%; observed
NFS free space 80,788,062,208 bytes exceeds the required 25,009,198,823 bytes
including the 10 GiB reserve. Preparation must recheck live CPU/memory/storage
and exact inputs immediately before launch.

Preserve the old 4B basis and all evidence. Verify the resulting new manifest
with the maintained actual-model CPU source/factor checker once after the build.
No GPU 4B run, fitting, campaign expansion, numerical acceptance artifact,
precision change in model execution or tolerance waiver is authorized.
Exact machine evidence is in
[the verdict](fp64-4B-preparation-launch-r1.json) and shared `audit/review-v17/`.
