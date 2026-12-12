# 4B own-run reference-assessment results

All 24 native fits are accepted: eight independent-gate, eight cutoff, and eight
rank-one LoRA fits. Each selected checkpoint is compared with its own run's dense
and initial reference assessment. The strict shared-baseline diagnostic remains
**FAIL** at absolute tolerance `1e-12` and relative tolerance zero. Native-fit
coverage and audited own-run comparisons are complete; common-assessment transfer
completion, global publication, and merge decisions remain separate.

The equal-task means below use eight tasks per method. Scores are percentages;
changes are percentage points. Full-precision values are in [macros.json](macros.json).

Within each 1.7B and 4B campaign, CounterFact validation selected one shared
learning rate per method for all eight tasks. The historical 0.6B runs used
task-specific learning rates. Cross-size comparisons therefore do not isolate model size under a
controlled size-only protocol. The equal-task macros average heterogeneous task
metrics and serve as descriptive summaries, with no macro confidence interval.

| Method | Own dense | Own initial | Selected | Change from own dense |
| --- | ---: | ---: | ---: | ---: |
| independent | 58.55 | 58.74 | 76.27 | +17.72 |
| cutoff | 58.55 | 58.55 | 63.16 | +4.61 |
| lora | 58.55 | 58.55 | 77.63 | +19.08 |

[results.md](results.md) contains all 24 task/method rows, paired intervals,
selection/final-step labels, sampled fitting CE, cost scope, and retained failures.
[comparisons.jsonl](comparisons.jsonl) preserves the audited machine-readable
comparison objects. Both files retain the original renderer's bytes.
[artifacts.json](artifacts.json) binds their hashes to the exact reporter,
scientific import source, 24-case map, 90 input archives, one collector execution,
and independent output audit. The maintained
[reporter](../../../summarize_supervised_campaign.py) has the same `cb6ff5e8…` byte
hash as the executed copy. Reproduction requires the external input archive and
the exact command/import composition recorded there, with a fresh output directory.

The interpretation retains these limits:

- Every contrast uses that task/method's own controls. The
  [shared-baseline diagnostic](shared-baseline-diagnostic.json) preserves its
  full-precision disagreement; rounded display values do not establish equivalence.
- Three cutoff fits retain step zero: HotpotQA, BiosGender, and TruthfulQA. Their
  selected states are the untrained near-open initialization.
- The three FEVER first fits retain their original incomplete reports and failed
  `resume_extended_state` checks. Method-specific linked proofs and zero-update
  finalizations support their scoped acceptance without manufacturing ordinary
  completed registries. Omitted portable replays remain omitted, with no new
  resume PASS.
- Fitting CE uses a fixed 128-example diagnostic sample. Paired bootstrap
  intervals use 2,000 assessment-group resamples conditional on selected
  checkpoints. They do not measure seed or pretraining uncertainty, and no macro
  confidence interval is inferred from the eight tasks.
- TruthfulQA MC2 contributes once to each primary macro. MC1 and pointwise
  true/false CE remain secondary; QA scorer loss and supervised CE retain their
  distinct definitions. CounterFact and TruthfulQA assessment groups were
  historically monitored.
- Native own-task LoRA initial assessments are measured here. The separate
  transfer report's LoRA initialization remains unmeasured; these values supply
  no replacement transfer control.
- Cost totals cover included measured fit and corrective attempts. Driver and
  corrective execution intervals retain their separate scopes; unknown proof
  timing and excluded pilot/qualification costs remain unknown. The report does
  not measure complete campaign cost or allocated-device hours.

Raw scorer rows, prompts/completions, paired-group archives, native checkpoints,
and model/factor tensors remain external. The original 23+1 partial output is
preserved alongside the separately audited 24+0 output. The collector's recorded
publication authorization remains `not_granted`; scoped verification supplies
no global scientific PASS.
