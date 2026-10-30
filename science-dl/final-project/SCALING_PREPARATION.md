# Preparing scaling checkpoints

**DO NOT MERGE — required verification failed.** Model-output acceptance,
adapter training/reload/resume, all-task scoring, and 3090/4090 execution
qualification are unverified. Preparation alone does not authorize research
launches. The numerical CLI also requires the reviewed generalized integration
from ticket 027; it must run from a frozen combined source snapshot.

`prepare_scaling_models.py` pins the two dense Base checkpoints, verifies each
published file identity, and streams every original MLP projection through the
maintained full thin-SVD implementation. Factors use the existing single-target
Qwen checkpoint codec. There is no second trainer or approximate factorization.

The agreed [model manifest](tickets/027-model-configured-supervised-runner.md)
contains complete ordered targets, resolved configuration, immutable
model/tokenizer revisions, file hashes and per-matrix factor references.
The preparation manifest describes artifacts; scientific numerical acceptance is
separate. The script never manufactures `accepted_roundoff=true` from weight
reconstruction errors.

Use an existing qualified general environment read-only. Keep `ROOT`, `CACHE`,
`TMPDIR` and `UV_CACHE_DIR` on shared NFS. Both hosts use the same files.
For example, after choosing those paths:

```sh
export CUDA_VISIBLE_DEVICES=''
export UV_PROJECT_ENVIRONMENT=/path/to/existing/qualified/general/runtime
export UV_CACHE_DIR="$ROOT/uv-cache" TMPDIR="$ROOT/tmp"
export HF_HUB_CACHE="$CACHE"
mkdir -p "$TMPDIR" "$CACHE"

uv run --no-sync python prepare_scaling_models.py metadata \
  --model Qwen/Qwen3-1.7B-Base --root "$ROOT/1.7B"
uv run --no-sync python prepare_scaling_models.py download \
  --model Qwen/Qwen3-1.7B-Base --root "$ROOT/1.7B" --cache "$CACHE"
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 uv run --no-sync python prepare_scaling_models.py factors \
  --model Qwen/Qwen3-1.7B-Base --root "$ROOT/1.7B" --threads 8 --device cpu --limit 1
```

Review the first actual matrix's timing and peak RSS before omitting `--limit`.
Repeat with the 4B model and a separate model output root after storage admission.
CPU default LAPACK and CUDA `gesvd` both use `full_matrices=False`; CUDA execution
requires a separately reviewed command and an allocated GPU UUID.

`--transpose-wide` calls the same maintained decomposition on `W.T` for wide
matrices and swaps the complete left/right factors back to the source orientation.
This can improve CPU reconstruction error and cost. It changes neither rank
nor precision and rechecks reconstruction against the original `W` at the
unchanged threshold. Per-target provenance explicitly records this choice.
Existing published factors are retained; the option applies only to missing
matrices. Factor generation holds a per-model lock to prevent duplicate writers.

After every factor exists, `verify-cpu --model ... --root ... --cache ...` loads
the actual pinned model/tokenizer on CPU. It checks resolved configuration,
complete module types/orientations/biases and every factor's source-weight
provenance, then records actual backbone and adapter parameter counts.
This is an architecture/identity check, without execution qualification.

For offline preparation, `metadata` accepts `--api-json` and `--config-json`.
The API document must include file blob metadata. `download --snapshot` verifies
an existing pinned snapshot without downloading. Small files are checked against
published Git blob IDs, large files against LFS SHA-256; every local file also
receives a SHA-256 reference. Retain the ordinary hub snapshot layout so the
generalized cache-only loader can resolve the pinned revision.

Each factor has a checksum, target dimensions, source/factor tensor provenance,
full rank, precision, algorithm/library, time and runtime evidence. Existing
files are hash-checked and reused. Partial work never produces a complete model
manifest. Interrupted files and mismatched evidence stop preparation for review;
the script does not delete or overwrite them.

Independent gates start at 0.99. Cutoff gates use the existing one-based singular
coordinate and `T(r)=32*r/1024`, initial cutoff `r+T(r)*log(99)` and bound
`r+2*T(r)*log(99)`. Thus `T/r=1/32` and the endpoint is 0.99 at every size.
The historical rank-1024 configuration is preserved, as is the continuous
profile at corresponding fractional-rank positions.

`qualify_scaling_numerics.py` wraps the maintained source-repeat/dense/factorized
fidelity helper on an explicit fitting-only fixture JSON:

```json
{"role":"fitting","examples":[{"example_id":"...","group_id":"...","question":"...","answer":"..."}]}
```

It preserves original elementwise flags and reports valid-token errors and CE.
The declared floor requires exact source repeat, original weight reconstruction,
maximum CE change below `1e-4`, source-relative errors below `1e-4` and
factorized/dense relative errors below `1e-5`. These are the existing control
thresholds, not a claim of sufficient scientific acceptance. Prediction controls,
near-open behavior, adapter updates/frozen state, selected reload/resume and
independent review remain required. The numerical CLI deliberately leaves
`accepted_roundoff=false` pending that review.

The initial numerical helper retains original and reconstructed dense matrices
on the GPU alongside factors. Account for that allocation separately from
training. Keeping replaced reference originals on CPU can reduce training memory
without changing precision or the method, but requires qualified installation
order and phased numerical controls. No precision change, factor truncation,
quantization, data shortening or reduced placement is an implicit OOM remedy.
