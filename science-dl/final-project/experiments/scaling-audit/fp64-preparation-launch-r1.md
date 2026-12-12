# Higher-accuracy factor preparation review

**DO NOT MERGE — required verification failed.** The prior dense and factorized
CE failures remain active. This review accepts one numerical preparation
operation, without granting scientific acceptance.

**Accepted: preparation may launch the one sealed eight-thread CPU build now
under root's explicit delegation.** The exact command is:

```sh
bash /millcreek/home/sunil/nyu-artifacts/science-dl/scaling/preparation/fp64-preparation-review-r1/run-cpu.sh
```

The independent review covers committed preparation `dc54013a56ed9a838d8b3f6e9c9ae7a7acbe9d71`.
All 210 read-only sealed source hashes verify; only preparation and its focused
test file differ from the reviewed r3 source. Their bytes match the independent
frozen-copy test run: **8 passed, 10 deselected in 6.44 seconds**. The cache-write
warning concerns the read-only source copy. The separately sealed eight-test run
also passes and its log hash verifies.

The explicit option performs `torch.linalg.svd(W.double(), full_matrices=False)`
on CPU in original orientation. All full-rank U/s/Vh factors are cast to FP32
before reconstruction and the unchanged `1e-5` guard. Source weight/bias digests,
factor digests, default CPU driver, compute/storage dtype and scale 1 are recorded
through the existing codec. No clipping, rank truncation or spectrum rescaling
occurs. Existing preparation defaults remain unchanged; resuming with another
compute precision is rejected.

The new directory contains only byte-identical original metadata/download
records and points to the same pinned 1.7B snapshot. It has no factors, final
manifest or console log at review. The command hides CUDA, uses the existing uv
runtime with `--no-sync`, sets eight threads and NFS cache/temp paths, rejects
existing factors/manifests and prevents console overwrite. The build emits a
separate model manifest whose identity binds the new factor checkpoint hashes.
Available NFS space exceeds the declared factor estimate plus 10 GiB reserve.
Preparation should check current CPU/memory/storage availability immediately
before the single launch and preserve any failed attempt without automatic retry.

The single-matrix probe's source, result, original-factor and model-manifest
hashes verify. Its reported 7.527× improvement is consistent with the measured
residual ratio. It supports trying this numerical fix, without establishing that
all 84 factors or downstream model CE checks will pass.

The [machine verdict](fp64-preparation-launch-r1.json) retains exact input,
source, command and test hashes. Plan SHA-256:
`16e0f0986c83482009188294f52923388b3a4e233336b36cef4488ef2e558316`.
Source manifest SHA-256:
`ba172fbadc1d0abe5e1bf8681ac5e263d8221f22af07b0505850c2ad589c68e1`.
Launch script SHA-256:
`a7758b369899552d91d2756800a412a3fceaf46df7485163db618407457a336b`.

No GPU controls, fitting, 4B/new-model work, model execution precision changes or
tolerance waiver are authorized. Original factors and evidence stay immutable.
`accepted_roundoff=false`; the new basis requires separate source-to-factor
verification and root-reviewed model-output controls.
