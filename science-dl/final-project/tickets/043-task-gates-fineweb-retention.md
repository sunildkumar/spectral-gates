# 043 · FineWeb loss after task-specific gate fitting

Test whether independent gates trained for supervised tasks change ordinary
next-token prediction. Reuse the frozen Qwen3-0.6B Base and the verified
task-specific independent checkpoints. This is evaluation only.

- Pin the task checkpoint registry and verify selected intervention state,
  base revision, precision, gate values, and SVD identities for each arm.
  Cover the eight existing source tasks at 0.6B. Use the accepted normalized
  T/F-selected TruthfulQA checkpoint if its exact lineage and state can be
  verified. Label any historical checkpoint by its actual selection metric
  and keep it distinct from the T/F follow-up. Preserve any no-op cases.
- Reuse the frozen [FineWeb evaluation](../experiments/base-evaluation/README.md):
  2,048 documents, 3,904 chunks and 1,430,285 scored tokens. Bind the exact
  inputs and masks. Pair models with the same target tokens, precision and
  scorer. Use the existing frozen-base score only if those identities and
  numerical provenance match. Otherwise remeasure it with the matched path.
- Verify reload and dense restoration. Save document-level NLL sums and token
  counts plus their hashes. Report token-weighted CE, gated-minus-base CE,
  and document-paired uncertainty, preserving inference scope. Higher loss
  indicates worse prediction on this corpus. Distinguish it from off-task
  classification transfer and from the historical FineWeb-trained fit.
- CPU-preflight the manifests, checkpoint availability and evaluator path.
  Run on released BS1/BS2 devices after qualification and preserve output
  provenance. No optimizer steps, checkpoint reselection, retuning, or
  additional benchmarks. Deliver a reproducible report and unmerged draft PR.

Execution is complete. See [FineWeb retention results](../experiments/fineweb-retention/results.md)
for all eight paired task comparisons, scope, costs, and artifact checks.
