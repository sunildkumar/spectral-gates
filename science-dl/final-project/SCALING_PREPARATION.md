# Preparing scaling checkpoints

**DO NOT MERGE — required GPU shape qualification failed.** The fresh 1.7B
basis has independently accepted bounded zero-update numerical controls; the
fresh 4B basis has passed CPU source/factor identity checks only. Remaining
model-output, training/reload/resume and hardware qualification gates are recorded
in [the status registry](experiments/scaling/preparation/status-v1.json).
Preparation alone does not authorize research launches. The numerical CLI also
requires the reviewed generalized integration from ticket 027; it must run from
a frozen combined source snapshot.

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

`--svd-compute-dtype float64` instead computes the full SVD on CPU in FP64,
then casts all factors to FP32 before checking reconstruction against the original
FP32 weight. It uses the same `1e-5` guard and checkpoint codec. The default remains
FP32 computation. FP64 computation requires the original orientation and cannot
combine with `--transpose-wide` or GPU preparation. Provenance distinguishes SVD
compute precision from factor storage and model execution precision. Use a fresh
preparation root with the existing pinned `metadata.json` and `download.json`;
the download record points to the shared snapshot without copying weights.
Resuming with a different compute precision is rejected. A new factor basis gets
its own manifest identity and requires full model-output qualification before use.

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

## Phased prediction and initialization controls

`qualify_scaling_controls.py` completes the no-update control protocol through
`scaling_control_helpers.py`. It reuses `qwen_gates`, the existing PEFT integration,
`AnswerOnlyCollator`, `answer_loss`, and `supervised_tasks.evaluate_task`.
It constructs no optimizer and does not enter the fitting runner. The reviewed
shared integration, including actual tokenizer identity and CPU original-weight
retention, must be present in its sealed combined source snapshot.

| Ordered form | Execution weights | Expected comparison |
| --- | --- | --- |
| Source, source repeat | Original dense backbone | Exact outputs and scorer results |
| Dense SVD | Full reconstructed matrices; originals on CPU | Recorded reconstruction floor |
| Factorized all-open | Full original factors; originals on CPU | Source and dense controls |
| Independent near-open | Same full factors, gates 0.99 | Intentional initialization effects |
| Cutoff near-open | Same full factors, rank-scaled cutoff profile | Intentional initialization effects |
| PEFT zero-update | Original backbone with maintained rank-1 adapters | Exact source identity, zero B |

Each form is installed on CPU before the execution model moves to its allocated
GPU. The form moves entirely back to CPU before original modules are restored;
the preceding handle is released before constructing the next form. Original
factor files and their CPU cache are shared and hash-checked. This avoids the
simultaneous source/dense/factorized GPU allocation at 4B. The wrapper records
actual reference residency, model bytes and peak allocated/reserved memory.
Dense reconstruction uses the execution device's FP32 matrix multiplication,
one matrix at a time, and stores the result on CPU until the full form is placed.

First freeze the existing numerical fitting examples and four declared
selection-validation groups per task. From a sealed combined source, with the
shared cache and read-only runtime configured:

```sh
CUDA_VISIBLE_DEVICES='' uv run --no-sync --project "$SOURCE" \
  python "$SOURCE/qualify_scaling_controls.py" freeze \
  --model-manifest "$ROOT/1.7B/model-manifest.json" \
  --model-manifest-sha256 "$MODEL_MANIFEST_SHA256" \
  --fixtures "$ROOT/fixtures/numerical-fitting-v1.json" \
  --task-fixtures "$ROOT/fixtures/task-fixture-declaration-v1.json" \
  --output "$ROOT/1.7B/control-fixtures-v1"
```

`fixture-manifest.json` records exact bundle hashes, token counts, shapes and
storage estimates. The frozen bundle preserves complete task protocols and
groups; TruthfulQA uses MC2 selection and separate pointwise supervised CE.
The token audit uses the actual pinned tokenizer, rejects truncation, and
retains complete continuation labels. Runtime additionally rejects historical
0.6B collator metadata for a larger model.

GPU execution requires `run`, the reviewed manifest/bundle/source byte hashes,
a unique output directory, explicit `--host`, `--gpu-uuid`, and `--lease-root`,
plus the matching visible UUID and deterministic cuBLAS configuration. It uses
the existing shared runner's lease and occupancy checks. CPU fixture creation
does not grant a GPU allocation. Exact per-host commands belong in the reviewed
artifact handoff rather than an implicit launch from this guide.

Each form retains CPU numerical output tensors, exact input/mask/label batches,
per-task scorer rows in JSONL, metric summaries, adapter counts/initialization,
state hashes and measured cost. Comparisons use the maintained numerical helper:
original strict valid/padded-position flags remain distinct from declared
relative-error/CE floor checks. Prediction indices/completions and token counts
must agree for reconstruction controls; MC2 score differences and pointwise CE
remain visible. Source-repeat and PEFT-zero require exact identity. Near-open
differences are recorded rather than treated as reconstruction failures.

Changed frozen state, missing task/row coverage, nonfinite outputs, or failed
declared comparisons stop the sequence and preserve evidence. Nonfinite tensors
are saved before the failure is raised. Full control output still records
`accepted_roundoff=false`; root and the independent auditor decide scientific
acceptance. The wrapper never writes `scientific-numerical-acceptance-v2.json`.
Fitting, selected reload/resume, long-shape and throughput qualification remain
separate work in the shared runner.

After a preserved CE-floor failure, a separately reviewed diagnostic recovery
may use `--collect-ce-violations`. It records the original false CE flags and
completes independent controls; it does not change either threshold or candidate
decision. Aggregate candidate checks remain false if any original criterion
fails, and acceptance remains false. Nonfinite effects, changed state/identity/
coverage/predictions, relative-error failures and exact source-repeat/LoRA
failures still stop execution. Default execution retains the original stop
behavior. Recovery requires a new seal, reviewed command and unique output.
