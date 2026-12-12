# 040 · CounterFact executed split overlap audit

Address the midterm question about paraphrase leakage using the memberships
actually bound to the reported CounterFact runs. This is a read-only CPU audit
of frozen data and artifacts. Keep the original split assignments and results.

## Scope and checks

- Verify the original CounterFact data hash, its ordered case IDs and prompt
  expansion, the historical LASER run binding, and the supervised campaign
  manifest, calibration pool, and role hashes. Trace the pinned plans or reports
  for the principal gate and LoRA comparisons. Check for distinct published
  memberships and label any scenario whose executed pin cannot be verified.
- Audit the LASER prompt-level calibration boundary separately from historical
  gate fitting / monitoring and from the supervised fitting, selection and
  assessment roles. Track the common transfer assessment separately where its
  whole-fact exclusions change the tested membership.
- For each ordered role pair report shared prompt IDs, shared fact IDs,
  subjects shared across different fact IDs, and the counts and fractions of
  destination prompts affected. Use a canonical subject ID only if the
  release provides one. Otherwise label matched normalized names as text
  matches, and report missing subject metadata.
- Distinguish shared fact exposure from distinct facts about the same named
  subject. Describe historical score monitoring and available evidence of
  actual test scoring without implying that a declared holdout was scored.

## Deliverables

Provide a reproducible audit, aggregate machine-readable counts and a concise
report with checked source identities, interpretation limits and links. Keep raw
dataset contents and large artifacts outside Git. No GPU runs, resplitting,
retraining, new model scores or changes to historical results.

[Audit report and reproduction](../experiments/counterfact-split-audit/README.md)
