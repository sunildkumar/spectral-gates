# 041 · Parameter-matched rank-1 LoRA on FEVER

How competitive is independent attenuation against randomly placed LoRA with
the same trainable parameter count? Use FEVER and Qwen3-0.6B Base only.

- Reuse [Ticket 039](https://github.com/sunildkumar/nyu/pull/142)'s executed FEVER
  split, scorer, base revision, initialization controls, fitting schedule,
  precision, evaluation cadence, and held-out assessment. The 039 split
  file SHA-256 is `b180948b8595c3296330b75e80f928ecb850b44c015c035bcfe4fdeb3f9f3bde`.
  Pin the finalized 039 independent-gate and full-coverage rank-1 LoRA
  runs before reporting comparisons. The verified trainer manifests are
  `ticket039/full-v1/independent/fit/run.json` (SHA-256
  `3db775ea6cde0fc3c4e8df1a6a042fc8f418d9f24412e17a71e1eecd8c05b8c0`) and
  `ticket039/full-v1/lora-r1/fit/run.json` (SHA-256
  `7c6c7ea6533c9ad3e327c2ad13a2dcc9160ab320d6e2c5f79ea93972e6ab4627`).
  Bind the selected outputs once available.
- Draw three subsets of 21 distinct matrices uniformly at random from the
  same 84 MLP matrices. Canonically sort full module paths, then draw without
  replacement within each subset using separate placement seeds 4101, 4102
  and 4103. Persist the literal ordered draws before reading any 041 scores.
  Keep the 039 rank-1 training and shuffle seeds fixed and keep subsets
  unstratified. Use rank 1, alpha 1, dropout 0, and the existing FEVER rank-1
  optimizer settings. No new tuning.
- Verify each subset has 86,016 trainable parameters and optimizer membership
  exactly matches its adapter tensors. Verify shared batch order, actual
  optimizer exposure, frozen state, finite updates, and reload. Validation
  accuracy selects checkpoints by the frozen 039 rule. Score each selected
  checkpoint once on the same held-out FEVER examples.
- Report the three placement lists and scores, their mean and range, and
  paired differences against the matched gates and full-coverage rank-1 LoRA.
  Separate placement variability from training-seed variability. The control
  matches the trainable budget while differing in which matrices can change.
- Reuse the qualified runner with a reviewed explicit target-list change.
  Prepare and verify on CPU while 039 runs. Launch only on a released,
  verified BS1/BS2 device. Keep 039 running and preserve artifacts and
  failures. Publish code, checks, and results through a draft feature PR.

[Completed results and evidence](../experiments/fever-matched-lora/results.md)

The [four-epoch early-stopping follow-up](../experiments/fever-matched-lora/results.md#four-epoch-cap-and-validation-based-early-stopping)
reran all five arms on the same FEVER split and retained the original
fixed-200 comparison. Matched rank-one LoRA averaged 79.19% assessment
accuracy versus 78.51% for the independent gates. All three paired intervals
against the gates include zero.
