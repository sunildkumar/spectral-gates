# LASER on Qwen3-0.6B Base

The port, smoke checks, and subsequent validation are merged. The complete
588-intervention calibration search finished on October 24, 2026 using the
[parallel runner](PARALLEL.md). The [run report and saved results](runs/2026-10-24-qwen3-0.6b-counterfact/README.md)
record selection and outcomes; [three programmatic figures](partial-figure2/README.md)
read those results directly. Held-out evaluation remains unrun.

The [historical smoke-test report](REPORT.md) records earlier numerical checks
and cost estimates; the [validation follow-up](review-fixes/REPORT.md) records
the memory fix and full-calibration timing. Older pause statements in those
reports describe their original checkpoints, not the current search status.

## Agreed protocol

- Model: `Qwen/Qwen3-0.6B-Base`, with the model and tokenizer pinned to the
  same immutable Hugging Face revision in each run's `config.json`.
- Data: the authors' CounterFact source and preprocessing: original JSON order,
  original prompt then its two paraphrases, true target prefixed by one space.
  No filtering, shuffling, or regrouping. Retain `case_id` and variant IDs.
- Split: first `int(0.2 * N)` processed examples for calibration, remaining
  examples for testing. Preserve and report any fact crossing that boundary.
  There is no gate-fitting split in this baseline. A crossing fact means the
  test partition is not fully independent at the fact level; this is retained
  deliberately for upstream fidelity, not concealed as a grouped split.
- Search: every layer, individually targeting `gate_proj`, `up_proj`, or
  `down_proj`, using retained fractions `{0.9, 0.8, 0.6, 0.2, 0.1, 0.05, 0.01}`:
  **588 interventions**, plus the unchanged baseline. The owner's follow-up adds
  Qwen's separate `up_proj` for MLP coverage. The earlier 392-candidate scope and
  timing estimates cover only `gate_proj`/`down_proj`, following Table 5's
  `U_in`/`U_out` and the upstream Llama mapping. The historical single-GPU runner
  retains that earlier grid; use the [parallel runner](PARALLEL.md) for the current grid.
- Each candidate starts from exactly unchanged weights. Rank is
  `int(min(weight.shape) * fraction)`, following upstream integer conversion.
- SVD: full reduced FP32 decomposition once per matrix, reused across ranks.
  On CUDA, explicitly use the QR-based `gesvd` driver.
  This deliberately replaces upstream randomized `torch.svd_lowrank(niter=2)`.
  Check relative Frobenius reconstruction error <= `1e-5` before use.
- Execution: FP32 weights and activations, eager attention, TF32 disabled,
  deterministic algorithms, seed 0. Local validation uses only physical GPU 0.
  The parallel runner can distribute the search over devices specified at invocation.
  Batched evaluation uses left-padded generation with attention masks and
  right-padded answer-loss inputs, excluding padding from each answer's loss.
  The teacher-forced loss pass does not create an unused KV cache, and full
  vocabulary logits are released before the next batch. Generation keeps its cache.
  The current parallel search defaults to batch size 128 following owner review
  of the measured memory headroom and small batch-dependent CE differences.
  Historical follow-ups at batch 32 and the original single-GPU CLI default 1
  remain documented as reference modes. No sorting or regrouping changes order.
- Primary accuracy: greedy raw-prompt completion, at most 10 new tokens,
  at least one new token as in the released Llama evaluator; lowercase and strip
  both strings, then check whether the answer occurs anywhere in completion-only
  text. No chat template, answer aliases, or word-boundary checks are added.
- Diagnostic only: apply the same matching to decoded prompt plus completion.
  This reproduces the upstream Llama evaluator's inclusion of prompt text and
  never participates in selection. Save all completions to audit substring matches.
- Loss: teacher-forced answer cross-entropy, excluding prompt tokens. Report
  both token-weighted and example-weighted means. Multi-token answers are retained.
  Joint tokenization is used when it preserves the generation prefix; if a BPE
  merge crosses that boundary, append separately encoded continuation tokens and
  require an exact decoded-text round trip. Record every fallback.
- Selection: highest calibration primary accuracy, then lowest token-mean answer
  cross-entropy. Remaining ties use stable enumeration order, with the unchanged
  baseline first. Retain the unchanged model if it wins this rule.
  Test mode rejects selections explicitly marked `full_calibration: false`
  before loading data/models or accessing CUDA.

The first smoke test is bounded to the first 32 calibration prompts and one
intervention: the final block's `gate_proj`, retaining 1% rank. This is a numerical
and runtime check, not a selected configuration or evidence of held-out benefit.
No test examples are evaluated during smoke or sweep. The split manifest records
the ordered fact IDs and deterministic expansion rule, identifying every example;
its small boundary excerpt is metadata, not a test evaluation.

## Commands

Run from the repository root. Use the committed project-local uv environment.
The original vendored requirements file remains unchanged as historical context;
the parent `pyproject.toml`/`uv.lock` define the Qwen-compatible runtime in the
`laser` dependency group. Always select `--no-default-groups --group laser`
for LASER: the project's default `cpu` group preserves the separate module,
MNIST, and CI workflows. The two PyTorch groups are mutually exclusive. Append
`--group dev` to a LASER command when pytest or Ruff is needed.
LASER uses its own ignored `.venv-laser`, while ordinary project commands use
`.venv`. The environment prefixes below apply only to each command; they do not
change the parent shell's environment. `run_search.sh` selects both the LASER
environment and group automatically.

```sh
export UV_CACHE_DIR="${TMPDIR:-/tmp}/nyu-final-project-uv-cache"
export UV_LINK_MODE=symlink
export PYTHONPYCACHEPREFIX="${TMPDIR:-/tmp}/nyu-final-project-pycache"
export HF_HOME="$PWD/.build/huggingface"
export HF_HUB_DISABLE_XET=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/nyu-final-project-matplotlib"
export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
UV_PROJECT_ENVIRONMENT="$PWD/science-dl/final-project/.venv-laser" \
uv sync --project science-dl/final-project --locked --no-default-groups --group laser
UV_PROJECT_ENVIRONMENT="$PWD/science-dl/final-project/.venv-laser" \
uv run --project science-dl/final-project --locked --no-default-groups --group laser python -m unittest discover \
  -s science-dl/final-project/tests -p 'test_laser_qwen.py' -v

UV_PROJECT_ENVIRONMENT="$PWD/science-dl/final-project/.venv-laser" \
uv run --project science-dl/final-project --locked --no-default-groups --group laser python \
  science-dl/final-project/vendor/laser/src/intervention_qwen3_counterfact.py smoke \
  --data .build/laser/counterfact.json \
  --output .build/laser/smoke-batch32 --smoke-examples 32 --batch-size 32 \
  --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd

python science-dl/final-project/experiments/laser/compare_smoke.py \
  science-dl/final-project/experiments/laser/smoke .build/laser/smoke-batch32 \
  --output .build/laser/batched-comparison.json
```

Output directories must be new, preventing accidental overwrites. Model weights
and raw data remain under ignored `.build/`; only intentional small result
artifacts are copied into this directory for review. The raw dataset's SHA-256 is
recorded; a fresh download must match it before treating a rerun as a reproduction.
For an exact smoke rerun, pass `--revision` from the saved configuration and use a
different output directory. GPU access requires running outside the app sandbox
on this host. The GPU-0 mask above reproduces the historical bounded checks;
use only the owner's agreed devices for the ongoing parallel search.

The package cache uses local temporary storage because extraction on this host's
shared filesystem is slow. The project-local `.venv-laser` links to that cache; keep it
available while using the environment, or recreate it with the group-specific
`uv sync` command above.

For the bounded batch-size tuning follow-up, use the same environment exports:

```sh
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
UV_PROJECT_ENVIRONMENT="$PWD/science-dl/final-project/.venv-laser" \
uv run --project science-dl/final-project --locked --no-default-groups --group laser --no-sync python \
  science-dl/final-project/experiments/laser/tune_batch_size.py \
  --data .build/laser/counterfact.json --output .build/laser/batch-tuning \
  --examples 512 --repeats 2
```

The tuning script reuses the evaluator without changing precision, attention,
tokenization, scoring, or projection/rank selection. It compares 32/64/128/256/512
on the first 512 calibration examples, with two repeats for the unchanged model
and fixed final-block gate intervention. It checks output agreement against the
batch-32 reference and retains the previous FP32 loss tolerances. It stops before
a projected or measured memory allocation would consume its 4 GiB reserve, or
after a CUDA out-of-memory error. Recommendations require both output agreement
and measured memory headroom. That tuning check did not evaluate test data or
run the full search.

The [loss-collection follow-up](loss-collection/REPORT.md) measures tokenization
of the entire calibration partition and compares per-batch loss transfers with
the original per-example transfers. The CE kernels and reductions are preserved;
only scalar collection changes. To reproduce the bounded comparison, use the
same environment exports, including `CUDA_VISIBLE_DEVICES=0`:

```sh
UV_PROJECT_ENVIRONMENT="$PWD/science-dl/final-project/.venv-laser" \
uv run --project science-dl/final-project --locked --no-default-groups --group laser --no-sync python \
  science-dl/final-project/experiments/laser/benchmark_loss_collection.py \
  --data .build/laser/counterfact.json --output .build/laser/loss-collection \
  --reference-revision d612f01 --examples 513 --batch-size 32 --repeats 4
```

The reference evaluator is loaded from the recorded Git commit. The benchmark
requires locally cached checkpoint files, alternates old/new timing order, and
fails if any per-example output or non-timing aggregate metric differs.

For the memory fix, full-calibration timing, and updated one/two/five-4090 search
estimates, see the [review-fix report](review-fixes/REPORT.md). Reproduce that
bounded validation using the same environment exports:

```sh
UV_PROJECT_ENVIRONMENT="$PWD/science-dl/final-project/.venv-laser" \
uv run --project science-dl/final-project --locked --no-default-groups --group laser --no-sync python \
  science-dl/final-project/experiments/laser/validate_search_memory.py \
  --data .build/laser/counterfact.json --output .build/laser/review-fixes \
  --reference-revision d6c154e --batch-size 128
```

This compares old/new batch-128 outputs, exercises the longest calibration
batches and all three late-layer MLP projections, then times the entire
calibration partition for the unchanged model and one fixed intervention.
It does not run the full grid or evaluate test examples.

For the owner-authorized search, use the [parallel runner commands](PARALLEL.md)
for the current three-projection search. The following historical commands
reproduce the earlier two-projection procedure. Substitute the reviewed immutable
revision. The runner never starts these modes automatically.

```sh
UV_PROJECT_ENVIRONMENT="$PWD/science-dl/final-project/.venv-laser" \
uv run --project science-dl/final-project --locked --no-default-groups --group laser python \
  science-dl/final-project/vendor/laser/src/intervention_qwen3_counterfact.py sweep \
  --data .build/laser/counterfact.json --output .build/laser/sweep \
  --revision REVIEWED_MODEL_COMMIT --batch-size 32

UV_PROJECT_ENVIRONMENT="$PWD/science-dl/final-project/.venv-laser" \
uv run --project science-dl/final-project --locked --no-default-groups --group laser python \
  science-dl/final-project/vendor/laser/src/intervention_qwen3_counterfact.py test \
  --data .build/laser/counterfact.json --output .build/laser/test \
  --selection .build/laser/sweep/selection.json --batch-size 32
```

The sweep saves per-candidate calibration generations/metrics and a selection file;
the separate test command evaluates only the unchanged model and selected
configuration. It checks that dataset digest and model revision match the sweep.
If the baseline is selected, the test command evaluates it only once.

The runtime estimate extrapolates the observed 32-example evaluation cost across
all candidates and calibration prompts. Generation lengths and data ordering can
change runtime, so this is not a guaranteed bound. SVD time and measured editing/
integrity-check overhead are estimated separately. Startup, tokenization preflight,
summary IO, and final testing are additional costs.

## Evidence and departures

- [LASER archived PDF](../../papers/laser/laser-arxiv-2312.13558v1.pdf),
  Appendix E.1–E.4 and Table 5: ordered 20%/80% validation/test proportion,
  generation scoring, rank grid, and MLP search. Ordering specifically comes from
  the upstream README; the paper itself states the proportions.
- [Vendored upstream README](../../vendor/laser/README.md): first-20% selection.
- [Upstream preprocessing](../../vendor/laser/scripts/get_counterfact.py).
- [Upstream Llama evaluator](../../vendor/laser/src/intervention_llama2_counterfact.py).
- [Upstream Llama mapping](../../vendor/laser/src/laser/llama2_laser.py).
- [Vendoring provenance](../../vendor/laser/PROVENANCE.md): all 54 upstream files
  retained byte-for-byte; hashes checked in the CPU test suite.

This reproduces LASER's procedure on a new checkpoint, with agreed corrections
and adaptations. It cannot reproduce GPT-J or Llama2 numeric scores on Qwen.
The full search is needed before deciding whether this baseline helps Qwen and
whether to reconsider the chosen model. A smoke-test gain or loss is insufficient.
