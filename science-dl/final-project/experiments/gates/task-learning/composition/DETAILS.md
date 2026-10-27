# Verification, provenance and reproduction

Pinned model: `Qwen/Qwen3-0.6B-Base`, revision
`da87bfb608c14b7cf20ba1ce41287e8de496c0cd`. Evaluation uses FP32, eager attention,
TF32 off, deterministic execution and batch size 16.


Both complete fitting and validation evaluations repeat exactly after saving
and reloading the combined checkpoint: per-example answer NLL, completions and
correctness agree. Removing either installed target and restoring its original
dense module exactly reproduces the separately loaded remaining intervention
on all 24 saved fitting diagnostics. The removed gated module is then restored;
its combined predictions match a fresh combined reload. These removal checks
do not substitute an all-open factorization for the original dense module.

Each pair contains exactly the two intended targets. Complete checkpoint
state equality preserves factors, gate logits, temperatures and provenance;
only gate parameters have trainability flags, and no optimizer is created.
Frozen-state digests agree through scoring/reload and the complete original
backbone, frozen flags and ungated module structure are restored afterward.

All-open source-repeat, dense-SVD and factorized controls retain their
original strict thresholds and flags. Scientific acceptance is separate and
uses the established numerical policy: exact source repeat, valid weight
reconstruction, relative output errors, answer-CE effects and greedy outputs.
Independent: 158 strict elementwise failures remain; maximum diagnostic answer-CE effect is 2.7656555e-05 nats/token, with unchanged greedy completions. All scientific acceptance controls pass.
Cutoff: 158 strict elementwise failures remain; maximum diagnostic answer-CE effect is 2.7656555e-05 nats/token, with unchanged greedy completions. All scientific acceptance controls pass.

The layer26 independent checkpoint is ticket011 Run3 `run03-lr03`, step 1000;
the layer26 learned cutoff is approximately 513.72. Layer27 independent selects
step 1000 and cutoff selects step 200 (1015.426758, temperature 32). Selection
uses fitting loss, including earliest tie-breaking; no validation-selected
alternative is substituted. Exact gate vectors and manifests are retained
in the per-formulation reports. Full checkpoint byte hashes, source identities
and factor hashes are in the artifact index and those reports.

Base, the original LASER reference and layer27 single measurements reuse
ticket013 evidence only after matching model/revision, ordered coverage,
dataset/manifest hashes, scorer/entry hashes, software, tokenization, batch
size and FP32/eager/deterministic/TF32-off settings. Reused row-file hashes
are checked. Layer26 singles are freshly scored, including fitting generation
accuracy missing from the historical cutoff report.

Every scored configuration covers exactly 10,518 fitting prompts/10,662
answer tokens and 2,631 validation prompts/2,640 answer tokens. Greedy completion
matching uses up to 10 new tokens and answer-only CE through the shared scorer.

[Exact metrics and all deltas](comparison.json) ·
[Independent evidence](independent.json) · [Cutoff evidence](cutoff.json) ·
[Artifacts, hashes and reuse checks](artifacts.json)

Repository validation passes 287 CPU tests and 11 subtests, plus lint and
formatting across the 72 maintained files. Both the PNG and the one-page PDF
were visually inspected. [Validation evidence](validation.json) also records
the unchanged historical lint findings outside the maintained CI scope.

## Compute and reproduction

- Independent: 961.78 seconds; peak allocated 3.874 GiB, reserved 5.438 GiB.
- Cutoff: 968.00 seconds; peak allocated 3.874 GiB, reserved 5.438 GiB.

One process runs per physical GPU: independent on 0, cutoff on 1. Times
include loading, diagnostics, full scoring/reload and verification; they
are process wall times, not kernel time. Jobs overlap. No wall-clock cap
or optimization budget applies to this fixed evaluation list.

From `science-dl/final-project`, prepare the locked general `.venv` once
with `uv sync --locked`; never synchronize it while jobs are running.
The separate historical LASER environment is unused.

```sh
export HF_HOME=/millcreek/home/sunil/nyu-artifacts/science-dl/ticket013/inputs/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
# Choose a NEW output root; existing evidence must not be overwritten.
export COMPOSITION_ROOT=/path/to/new/persistent/output
CUDA_VISIBLE_DEVICES=0 uv run --locked --no-sync python \
  experiments/gates/task-learning/combine_interventions.py \
  --artifact-index experiments/gates/task-learning/second-matrix/artifacts.json \
  --formulation independent --output "$COMPOSITION_ROOT/independent" &
CUDA_VISIBLE_DEVICES=1 uv run --locked --no-sync python \
  experiments/gates/task-learning/combine_interventions.py \
  --artifact-index experiments/gates/task-learning/second-matrix/artifacts.json \
  --formulation cutoff --output "$COMPOSITION_ROOT/cutoff" &
wait
CUDA_VISIBLE_DEVICES='' uv run --locked --no-sync python \
  experiments/gates/task-learning/report_composition.py \
  --root "$COMPOSITION_ROOT" --output /path/to/new/report
```

Persistent artifacts: `/millcreek/home/sunil/nyu-artifacts/science-dl/ticket014`. Large checkpoints, cached model/data
and raw predictions remain outside Git. The exact saved combined artifacts
provide the unchanged-pair reference for ticket015; no ticket015 run is started.
