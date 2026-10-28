# Rank-one supervised LoRA preparation

**CPU implementation verified; research campaign incomplete. Keep the PR draft.**
GPU profiling, LR pilots, real-task recovery checks, fitting and assessment remain
unverified. No GPU allocation is claimed by this preparation.

The comparison fits rank-one additive adapters on all 84 MLP projections of
Qwen3-0.6B-Base revision `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`.
The cached model's actual shapes are `[3072, 1024]` for gate/up and `[1024, 3072]`
for down projections. This gives 344,064 adapter parameters, versus 86,016
independent spectral logits or 84 cutoff logits. These are unequal budgets.
No rank sweep or restricted-placement parameter matching is proposed.

## Implementation and contracts

[`lora_adapters.py`](../../../lora_adapters.py) computes
`base(x) + B(A(x))`: rank 1, alpha 1, scaling 1, dropout 0, Kaiming-uniform A
and exactly zero B. Attention, original MLP weights, biases, embeddings and head
remain frozen. All target modules are resolved before installation.
The existing shared runtime has PyTorch 2.14.1+cu126 and Transformers 5.20.2;
PEFT is absent. The small native PyTorch wrapper avoids a new framework or any
shared-environment change. No quantization or mixed precision is introduced.

[`lora_campaign.py`](../../../lora_campaign.py) prepares eight configurations
from the hash-checked 023 plan and replayed 022 manifest. It deliberately leaves
LRs and devices null and provides no training/dispatch CLI.
[`declared-jobs.jsonl`](declared-jobs.jsonl) retains one configuration per task.
Use `supervised_campaign.build_task` to construct a task from its fitting and
selection roles, then `build_lora_trainer` with an explicitly resolved `RunConfig`.
This uses `GateTrainer` and its ordinary answer-only CE, whole-window target
normalization, seeded sampler, optimizer, selected checkpoints and stopping state.
The shared runner changes only add adapter diagnostics/identity and allow codecs
to own their checkpoint envelope; the gate path remains covered by its tests.

The eight task configurations retain effective batch 128, initialization/training/
shuffle seeds 11/13/17, split seed 22, FP32/eager numerics and the 021 exposure
policy: four-epoch ceiling, evaluation every 0.25 epochs, 0.5-epoch grace,
0.75-epoch patience and strict score-anchor improvement greater than 0.001.
Primary score selects, supervised validation CE breaks ties, earliest exact tie
wins; CE cannot reset patience. TruthfulQA fits pointwise true/false responses,
selects on MC2 probability mass and keeps MC1/pointwise accuracy secondary.
No assessment enters fitting or tuning.

### Checkpoints and transfer

`LoRACheckpoints.snapshot/load` store only the 168 adapter tensors plus a manifest.
The manifest binds the pinned revision, SHA256 of **all** original model state
(including biases/head/embeddings), ordered target shapes and adapter settings.
Load rejects wrong frozen weights, altered revision/settings, missing targets,
wrong shapes/dtypes and nonfinite tensors; failed loads restore original modules.
Load preserves Torch RNG. Initial/final/selected integrity checks should use
`backbone_digest`, which excludes adapters and canonicalizes wrapper names.
Snapshots do not repeatedly hash the backbone at each selection event.

The shared trainer retains legacy filenames `best/gates.pt`, `gates.pt` and
`selected_gates.pt`; their payload format is explicitly `qwen-mlp-lora`, not a
spectral checkpoint. Resume preserves selection, patience, scheduler/optimizer,
RNG and data cursor through the same trainer. For 025, load a selected snapshot
through `LoRACheckpoints` on its exact frozen base; never pass it to `qg.load_gates`.
The eventual registry must retain source task/plan/data identities, selected
step/metrics, checkpoint/report hashes and per-group evaluation references.
Transfer uses 022 common-assessment subsets and cannot reuse incompatible
reference-assessment diagonals.

## CPU evidence

[`pinned-model-cpu.json`](pinned-model-cpu.json) records the cached pretrained
model check: all 84 actual modules, all three parameter counts, exact unchanged
synthetic-token logits at initialization and after reload, exact frozen-state
hashes and adapter-only trainability. It loads no benchmark data and performs
zero optimizer updates.

[`cpu-validation.json`](cpu-validation.json) records commands, source hashes,
test results and persistent evidence references. The tiny random-Qwen fixtures
cover exact identity, all-target gradients, optimizer membership, unchanged
frozen tensors, direct masked/shifted loss, unequal target lengths and epoch-final
partial windows, selected reload, relocated resume with exact optimizer/data/
selection/patience continuity, and replay after interruption inside accumulation.
The real 022 TruthfulQA fixture is parameterized over independent gates, cutoffs
and LoRA, preserving pointwise CE separately from MC2's QA-answer losses.
These checks establish implementation behavior, not task-performance results.

## Proposed GPU stage — requires root review and allocation

1. Freeze the reviewed source/config hashes and obtain an explicit host/UUID
   allocation after prior jobs release it. Keep all outputs beneath the unique
   persistent `ticket024` artifact root. Reuse the general environment read-only
   with `uv run --no-sync`; do not synchronize it on either shared-NFS host.
2. Qualify each task adapter and initial logits, then profile the longest real
   fitting row with the declared microbatch and, if feasible, one doubled
   microbatch dividing 128. Profile three effective-batch updates for throughput
   and memory; distinguish tokenization, validation and I/O. Preserve target
   counts/order. Initial capacity failures stop qualification for review.
3. Proposed bounded LR tuning: `1e-4`, `3e-4`, `1e-3`, each at most 0.5 fitting
   epochs per task (24 candidate fits total). Use identical initialization and
   seed roles, fitting/selection only, default quarter-epoch measurements and
   actual rounded update counts. Compare selected primary scores, then CE,
   earliest selected step and lower LR on exact ties. Record all candidate
   curves, exposure, validation access, runtime and VRAM, including failures.
   This is a proposal, not approval for those runs.
4. Restart each winner from its zero-update initialization and fit with the
   frozen four-epoch policy. Verify initial/final/selected integrity, exact
   exposure, selected reload and a relocated resumed-update comparison on the
   actual model before accepting its results. No automatic budget extension.
5. After selection finishes, evaluate matched reference assessment and all
   TruthfulQA variants. Initial LoRA is the base control; include 023's separate
   near-open gate controls. Preserve per-group outputs for paired comparisons
   and 025. Record tuning and training costs separately for both methods.
   Comparisons wait for completed, reviewed 023 selected results.

## Reproduction

From `science-dl/final-project`, set `UV_PROJECT_ENVIRONMENT` to the existing
compatible general environment. Set `UV_CACHE_DIR` and `MPLCONFIGDIR` to writable
scratch locations if necessary.

```sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
uv run --no-sync pytest -q tests/test_lora.py tests/test_gate_training.py \
  tests/test_supervised_training.py tests/test_supervised_campaign.py \
  tests/test_gate_data.py tests/test_supervised_tasks.py
uv run --no-sync python verify_lora_cpu.py --output /path/to/new/pinned-model-cpu.json
uv run --no-sync python lora_campaign.py \
  --gate-plan /path/to/ticket023/plan-v2.json \
  --artifact-root /path/to/ticket024 --output /path/to/new/plan.json
```

Set `HF_HOME` to the existing pinned-model cache for the pretrained check.
No dependency installation, download, GPU job or benchmark assessment is needed
for these commands.
