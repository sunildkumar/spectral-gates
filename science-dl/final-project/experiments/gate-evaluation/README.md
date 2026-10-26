# Shared-evaluation verification

The ticket-009 evaluation wrapper passed CPU fixtures and the bounded pretrained
check on October 25, 2026 in America/New_York (October 26 UTC). Base and fixed
LASER matched the original evaluator exactly on both explicit subsets. Saved
independent and cutoff gates reproduced their in-memory rows exactly.
This checks evaluation machinery; it includes no gate optimization or test scoring.

## Evidence and runtime

- [Raw verification report](verification.json): exact IDs, all method metrics,
  parity/reload checks, unchanged reconstruction diagnostics, time, and memory.
- [Runtime and artifact hashes](runtime.json): software, precision, model/data
  identities, scoring, fixtures, source hashes, and hashes of all 33 local outputs.
- [Initial CPU test output](cpu-tests.txt): **181 tests and 11 subtests passed**.
- [Resume-regression CPU test output](cpu-resume-tests.txt): **183 tests and
  11 subtests passed** after adding validation-attempt isolation.
- [Training-tokenizer metadata](tokenizer5-inspection.json): actual cached
  Transformers-5 tokenizer provenance, checked without loading a model or GPU.
- [Evaluation API and commands](../../GATE_EVALUATION.md).

The private project-local environment was
`science-dl/final-project/.build/evaluation-env`, synchronized from the committed
lockfile's `laser` and `dev` groups using the existing package cache. Runtime:
PyTorch **2.8.0+cu126**, Transformers **4.57.6**, tokenizers **0.22.2**,
huggingface-hub **0.36.2**, NumPy **2.5.4**, Python **3.13.1**, CUDA **12.6**.
These preserve the validated LASER dependency versions. No dependency declarations
or lockfile changed. An initial interrupted environment copy was discarded from
verification; no other agent's environment was changed.

The ticket-008 contract was inspected at commit
`b8ad81f73f7539d2efefb28aef97ff9e3ddf7a3f`, without importing its branch:
`validation_hook(model, optimizer_step)` returns finite scalar metrics;
`gates.pt` contains the ticket-006 handle checkpoint. The hook returns
`primary_accuracy` and `token_mean_answer_loss`; the runner owns
accuracy/loss/earliest-step checkpoint selection and resume state. CPU fixtures
exercise that callable and its resume-safe handle getter without requiring the
unreviewed runner. This report establishes LASER-runtime parity, not numerical
equivalence with ticket 008's separate PyTorch/Transformers 5 training runtime.

## Fixed inputs and results

The agreed model/tokenizer revision was
`Qwen/Qwen3-0.6B-Base@da87bfb608c14b7cf20ba1ce41287e8de496c0cd`.
The committed ticket-007 manifest and original CounterFact bytes were validated
before each method. All methods used exactly the manifest's 24 diagnostic fitting
IDs and the first 24 validation IDs, recorded in the raw report. The fitting and
validation facts are disjoint; no test examples were evaluated.

The base model used FP32/eager attention, disabled TF32, deterministic algorithms,
and batch size 4. The fixed LASER fixture was layer 26 `down_proj`, retaining
60% rank (614 components). Gate fixtures used layer 0 `gate_proj`, original
singular values, and shared FP32/`gesvd` factors per partition:
independent gates initialized to 0.9; cutoff initialized to 614.4 with temperature
8. Both checkpoints were saved, restored into the base model, and rescored.
These are unoptimized initial states, not learned task-performance results.

| Partition | Method | Primary accuracy | Token-mean answer CE |
| --- | --- | ---: | ---: |
| Diagnostics, 24 | Base | 33.3333% | 5.816842417 |
| Diagnostics, 24 | Fixed LASER, layer 26 | 41.6667% | 5.489833911 |
| Diagnostics, 24 | Independent fixture, layer 0 | 33.3333% | 5.764268080 |
| Diagnostics, 24 | Cutoff fixture, layer 0 | 33.3333% | 5.795443162 |
| Validation, 24 | Base | 25.0000% | 7.018105048 |
| Validation, 24 | Fixed LASER, layer 26 | 29.1667% | 6.541082631 |
| Validation, 24 | Independent fixture, layer 0 | 20.8333% | 7.006148131 |
| Validation, 24 | Cutoff fixture, layer 0 | 25.0000% | 6.996915335 |

Base and fixed LASER each matched every original-evaluator row, including
completion, primary/diagnostic correctness, summed/mean NLL, token counts, and
boundary mode, **exactly** on both subsets. All original aggregate metrics were
also exact, excluding elapsed time. Both saved gate formulations reproduced
their in-memory rows exactly on both subsets. No tolerance was relaxed.

All 48 answers in these bounded real subsets happen to be single tokens, so their
token-mean and example-mean CE coincide. The CPU suite supplies the unequal-length,
multi-token, boundary-fallback, causal-shift, and padding-reduction evidence.
Prompt-inclusive accuracy remains diagnostic; it differs from primary accuracy
for several of these evaluations.

## Reconstruction and numerical limits

The all-open layer-0 fixture used the first three diagnostic examples, with the
unchanged ticket-006 thresholds: relative weight error at most `1e-5`, and output
element errors at most `1e-4 + 1e-4 * abs(reference)`.
Both gate formulations produced the same reconstruction checks:

| Check | Result |
| --- | --- |
| Weight relative error | `5.049698302e-6`, pass |
| Valid projection-output maximum absolute difference | `1.907348633e-5`, pass |
| Valid-token logit maximum absolute difference | `1.029968262e-4`, pass under the combined absolute/relative threshold |
| All-position logit maximum absolute difference | `3.914833069e-4`, strict check fails |

**The strict all-position failures remain failures in the raw report**, including
each reconstruction's `passed: false`. No valid-token check failed. The overall
verification `passed: true` applies the already accepted
[ticket-006 masked-padding rule](../../QWEN_GATES.md#acceptance-decision-masked-padding):
right-padding-query logits do not enter answer CE, and generation uses left
padding. The scorer crops the loss pass to each real sequence length.
This does not establish parity for a future objective consuming padded logits.
No investigation or modification of ticket 008's layer-27 failure was performed.

## Exact commands

Run from `science-dl/final-project` in this worktree. The model and dataset paths
below are the existing shared immutable cache, read without downloading or editing
another worktree's sources:

```sh
export UV_CACHE_DIR=/tmp/nyu-final-project-uv-cache
export UV_PROJECT_ENVIRONMENT="$PWD/.build/evaluation-env"
uv sync --locked --no-default-groups --group laser --group dev --link-mode symlink

OMP_NUM_THREADS=1 uv run --locked --no-default-groups --group laser --group dev pytest -q
uv run --locked --no-default-groups --group laser --group dev ruff check \
  gate_evaluation.py tests/test_gate_evaluation.py experiments/gate-evaluation/verify.py
uv run --locked --no-default-groups --group laser --group dev ruff format --check \
  gate_evaluation.py tests/test_gate_evaluation.py experiments/gate-evaluation/verify.py

nvidia-smi --id=0 --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv

timeout 1800s env CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  HF_HOME=/millcreek/home/sunil/.codex/worktrees/7f40/nyu/.build/huggingface \
  HF_HUB_OFFLINE=1 UV_CACHE_DIR=/tmp/nyu-final-project-uv-cache \
  UV_PROJECT_ENVIRONMENT="$PWD/.build/evaluation-env" OMP_NUM_THREADS=1 \
  uv run --locked --no-default-groups --group laser \
  python experiments/gate-evaluation/verify.py \
  --dataset /millcreek/home/sunil/.codex/worktrees/7f40/nyu/.build/laser/counterfact.json \
  --manifest experiments/gates/data/counterfact-split-v1.json \
  --output .build/gate-evaluation-verification \
  > .build/gate-evaluation-verification.log 2>&1
```

The GPU command exited **0** after **72.483 seconds**, including model loading,
SVD, scoring, parity calls, and checkpoint IO; the hard ceiling was 1,800 seconds.
Peak allocated memory was **2,689,128,960 bytes**; peak reserved memory was
**2,805,989,376 bytes**. Only Bumbershoot2 physical GPU 0
(`NVIDIA GeForce RTX 4090`, driver `560.35.05`) was exposed, as logical `cuda:0`.
The post-exit checks above returned **2 MiB, 0% utilization, no compute processes**:
GPU 0 was released. GPU 1 was not used or modified.

Full predictions, results, and checkpoints remain under the ignored
`.build/gate-evaluation-verification/`; their digests are retained in `runtime.json`.
The small copied reports preserve measured evidence without adding weights to Git.

## Interpretation and handoff

The fixed layer-26 LASER reference was chosen using historical full-calibration
results. The subsequently defined gate validation subset was inside that
calibration data. Its scores here are **not validation-independent selection
evidence**. Resubsetting cannot remove prior information access. The layer-0 gate
fixture serves a separate infrastructure purpose and does not change ticket 011's
selected layer-26 task-learning target.

No optimization, checkpoint search, LASER sweep, test evaluation, tickets 010–012,
or claim of learned improvement is included. Ticket 008 can use the hook and
existing `gates.pt` contract without adopting any evaluator-owned selection state.

## Resume and training-tokenizer integration

Validation now writes `step-N/attempt-000/`, then `attempt-001/` and later unused
attempts when the same optimizer step is repeated. This preserves an earlier
completed or partial evaluation when training resumes from a checkpoint before
that step. The standalone evaluator still refuses an existing destination.
Two CPU regression cases repeat the same callback step, with and without a
partial prior attempt, and verify unchanged old files, identical metrics other
than elapsed time, and exact mixed-mode/parameter restoration after each call.
The full suite passes **183 tests and 11 subtests**, and Ruff checks pass.
Only callback output-directory selection changed; scoring code and original
GPU reports remain unchanged. The source hash in `runtime.json` identifies the
original GPU-verified revision, before this callback-only follow-up. No GPU was
used for the follow-up.

The actual pinned tokenizer was separately loaded with ticket 008's tokenizer
runtime: Transformers **5.20.2**, tokenizers **0.23.3**, huggingface-hub **2.3.0**.
The check reproduced the shared loader's configuration-path verification and
`AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)`
call. It loaded no model, exposed no CUDA devices, and used its own project-local
`.build/tokenizer5-env`; the training and baseline environments were untouched.

The returned `Qwen2Tokenizer` has no `init_kwargs["_commit_hash"]`, but its
`vocab_file` and `merges_file` both retain paths inside immutable snapshot
`da87bfb608c14b7cf20ba1ce41287e8de496c0cd`; `tokenizer_file` is `None`.
Its name matches the pinned model. These values satisfy `_validate_identity`'s
existing retained-vocabulary-path fallback. No provenance stamp, shared-loader
change, or relaxed identity check is needed for that tokenizer. This check covers
tokenizer identity, not full-model numerical equivalence across runtimes.

The CPU-only metadata inspection can be reproduced after installing the exact
three tokenizer package versions into a private environment with uv:

```sh
UV_CACHE_DIR=/tmp/nyu-final-project-uv-cache uv venv .build/tokenizer5-env
UV_CACHE_DIR=/tmp/nyu-final-project-uv-cache uv pip install \
  --python .build/tokenizer5-env/bin/python --link-mode symlink \
  'transformers==5.20.2' 'tokenizers==0.23.3' 'huggingface-hub==2.3.0'

CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 \
HF_HOME=/millcreek/home/sunil/.codex/worktrees/7f40/nyu/.build/huggingface \
uv run --no-project .build/tokenizer5-env/bin/python - <<'PY'
from transformers import AutoTokenizer
from transformers.utils.hub import cached_file, extract_commit_hash
model = "Qwen/Qwen3-0.6B-Base"
revision = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
options = dict(revision=revision, local_files_only=True)
for filename in ("config.json", "tokenizer_config.json"):
    assert extract_commit_hash(cached_file(model, filename, **options), None) == revision
tokenizer = AutoTokenizer.from_pretrained(model, **options)
print(tokenizer.name_or_path, tokenizer.init_kwargs.get("_commit_hash"))
for name in ("vocab_file", "merges_file", "tokenizer_file"):
    print(name, tokenizer.init_kwargs.get(name))
PY
```
