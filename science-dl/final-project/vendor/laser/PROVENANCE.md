# Vendored LASER

Upstream: https://github.com/pratyushasharma/laser

Revision: `d391375b0e49f9ed0133bed38f36570c2d1d2043`.

The entire source archive at that revision is copied as ordinary files, including
the upstream README, dependency declarations, scripts, and MIT license. Git metadata
is excluded. The original dependency pin is retained for provenance; use the
parent project's uv environment for Qwen3, which requires newer Transformers.

Local changes:

- Added `src/laser/qwen3_laser.py`, extending the upstream Llama projection
  mappings and AbstractLaser update helpers. It uses one FP32 full reduced SVD
  per matrix, reused across ranks, instead of upstream randomized SVD.
- Added `src/intervention_qwen3_counterfact.py`, adapting the upstream CounterFact
  preprocessing/evaluation procedure with fact IDs, an explicit ordered split,
  multi-token answer loss, and completion-only primary matching. Legacy
  prompt-plus-completion matching is diagnostic only.
  The batched FP32 follow-up adds explicit generation/loss padding masks and
  per-example answer-loss slicing, preserving order and early-EOS token counts.
  Loss scalars are collected with one device-to-host transfer per batch;
  per-example cross-entropy kernels and reductions are unchanged.
  The full-sequence teacher-forced pass disables its unused KV cache, and
  vocabulary logits are released after loss collection before the next batch.
  Generation retains its cache. Test mode rejects explicitly partial calibration
  selections before data/model loading or CUDA access.
  The launchers select expandable CUDA allocator segments before initialization
  and record the setting, avoiding fragmentation from variable padded lengths
  without changing model arithmetic.
- All existing upstream files are unchanged. The new runner calls the Qwen adapter
  directly, leaving the legacy wrapper and its model dispatch untouched.

See `../../experiments/laser/README.md` for decisions, commands, and results.
