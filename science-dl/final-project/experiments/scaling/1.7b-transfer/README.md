# Qwen3-1.7B common-assessment transfer

[Audited results](results.md) cover all 192 selected source/destination cells,
24 complete source macros and 56 secondary TruthfulQA measurements. The fixed
Qwen3-1.7B checkpoints were evaluated in two disjoint execution scopes:
independent gates first, followed by cutoff gates and rank-1 PEFT LoRA. No
checkpoint was selected or refitted using transfer scores.

Each source retains its own scope's freshly measured dense base and gate
initialization. There are four control reports across the two scopes. LoRA
initialization was not measured: its initialization scores, contrasts and paired
intervals remain null/N/A, including the explicitly unmeasured panel below.
The unchanged `1e-12` primary-score diagnostic passes across these two transfer
scope bases. This does not waive the earlier full-fit shared-base failure or
establish model-state, logit or CE equivalence.

![Raw scores and paired contrasts for the three intervention families](transfer.png)

[Source macros](source-macros.md), [secondary TruthfulQA tables](truthful-secondary.md)
and the compact JSONL files retain aggregate scores, losses, coverage counts and
paired intervals. The independent output audit recomputed all 416 paired
intervals. Each uses 2,000 whole-destination-group bootstrap draws with seed 25;
these intervals condition on fixed checkpoints and do not measure seed or
eight-task replication uncertainty. Only MC2 receives a primary TruthfulQA macro
weight. Assessment has historical project access; identity exclusions do not
establish semantic or pretraining decontamination.

The [artifact index](artifacts.json) binds the original plans, native summary,
28 model reports, five qualifications, executed source snapshot, separately
reviewed report consumer and actual output audit. Native model-job durations sum
to 51,827.37653827667 seconds; qualifications add 997.2263188362122 seconds.
These are cumulative process durations, including loading and scoring, rather
than isolated kernel time or fleet wall time. CUDA peaks are running worker
bounds rather than independent per-job maxima.

The checked-in generated files preserve their original bytes. Per-example/group
archives, prompts, completions and model/factor/checkpoint tensors remain in the
durable artifact directory referenced by the index. Reproduction uses the exact
hash-bound source, input manifest and execution receipt recorded there.
