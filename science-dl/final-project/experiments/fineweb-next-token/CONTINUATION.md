# Independent first-pass continuation

**Status: complete and verified; awaiting PR review, unmerged. GPU 0 is released.**
The independent continuation completes the existing first pass at step **956**,
which LM validation selects: CE **3.052758077**, macro **47.747731981**.
Relative to the original step-400 model, CE falls **0.000445478** and macro
increases **0.088289 points**. The original two-formulation study is preserved.

The [complete result table, regressions and curves](continuation/RESULTS.md)
separates initialization, original step 400, selected/final step 956 and the
descriptive macro peak at step 750. The latter does not control selection.
This is one training lineage with modest additional gains, not a convergence
claim. Execution takes **122.86 minutes / 2.0476 allocated GPU-hours**, including
evaluation, with peak allocated/reserved memory **16.141 / 17.562 GB**.

The owner requested that the stopped independent run consume the previously
unseen remainder of its existing prepared training partition. This continuation
resumes the original `independent-v1/checkpoint-400`, including gates, Adam
moments, cosine scheduler, RNG, data cursor, prior LM-selected gates and
evaluation history. It introduces no data expansion or hyperparameter search.
Cutoff training is unchanged.

The endpoint is **step 956**, adding **556 updates**, **35,533 chunks** and
**12,958,245 valid targets**. Total first-pass exposure is **61,133 unique chunks
and 22,284,357 targets** across 32,768 documents. The last accumulation window
has **13 chunks / 4,751 targets** and uses that actual target denominator.
Microbatch 4 × accumulation 16, context 512, Adam LR 0.03 and the original
1,000-update cosine horizon remain unchanged. No consumed chunk is replayed.
The final saved cursor is epoch 1 / cursor 0 after 61,133 committed chunks;
no update from the second pass is performed.

This explicitly changes the effect of the original plateau rule: the new
driver ignores its stop signal for this continuation only. The original stopped
state remains intact, and later LM patience diagnostics remain recorded.
Minimum LM validation CE still selects the checkpoint, including the prior
step-400 best and earliest exact ties. LM cadence remains 100 updates,
downstream cadence 250, with final and selected-reload measurements. No
downstream result controls training or selection. Finishing this particular
remaining first pass is the requested endpoint; shared Trainer stopping policy
is unchanged.

`complete_fineweb_first_pass.py` uses the existing Trainer, sampler, objective,
checkpoint codec and evaluation journal without changing their source bytes.
It binds its additional driver separately in the continuation identity and
requires every other training-identity field to equal the exact parent.
The parent checkpoint and every original artifact are hash-bound in
`lineage.json`. Both step-400 evaluations must reuse exact gate/model/evaluator
identities and verified artifact hashes; a cache miss aborts before training.
Restored optimizer, scheduler, gates, cursor, selection, stop state and RNG
are checked before the first resumed update. Every resumed chunk window is
checked against the unseen suffix, including the final target denominator.

Persistent continuation output:
`/millcreek/home/sunil/nyu-artifacts/science-dl/ticket020/independent-first-pass-v1`.
The parent directory, original raw artifacts, figures and reported results
remain immutable. Launch source is commit
`e3816cb08e0d07bd945dd9062b72dbcc0a7e3575`; the new driver has its own hash in
the lineage. Startup checks confirm exact gates, optimizer, scheduler, cursor,
selection, stopped state and Python/NumPy/CPU/CUDA RNG. Both step-400 evaluation
events were reused with no journal changes. Step 401 consumed the next 64
unseen chunks / 23,817 targets at the restored LR 0.01963525491562421.
Observed startup evidence is retained in
`independent-first-pass-start-verified-v1.json` beside the launch record.

The final audit verifies all 956 windows, 207 raw evaluation artifacts, exact
selected-reload LM and all ten task metrics, all 84 final Adam counters and
every learning rate against the original cosine schedule. All 161 parent-run
files and 30 previously published result/history/gate/figure/summary references
remain unchanged. The two new CPU continuation tests pass, and all four
continuation figures were visually inspected.

`checkpoint-956/` retains the final optimizer, scheduler and RNG state before
end-of-run evaluation; its runner metadata still names the prior step-900 best.
`final/runner.json` and `best/` hold the post-evaluation step-956 selection.
The [artifact index](continuation/artifacts.json) records these phases and binds
the full raw histories, profiles, checkpoints and closure evidence. The 956
training-loss rows are packed into seven JSON lines with exact reconstruction
and a recorded canonical digest.

Tracking is a separate **offline** W&B run `pxajhajw` with local scalar/config
records. Automatic approval review rejected the CoreWeave export of private
configuration and metrics because it did not accept delegated authorization.
No automatic synchronization is performed. The launch record retains the full
reason and actual command:
`/millcreek/home/sunil/nyu-artifacts/science-dl/ticket020/independent-first-pass-launch-v1.json`.

Reproduce from `science-dl/final-project` using the existing general environment
and cache/numerical settings described in the
[runner guide](../../FINEWEB_GATE_TRAINING.md):

Use the recorded continuation source commit
`e3816cb08e0d07bd945dd9062b72dbcc0a7e3575` for this historical resume.
The current runner adds configurable initialization for a separate experiment;
the continuation's byte-identity guard deliberately rejects that changed runner.

```sh
CUDA_VISIBLE_DEVICES=0 uv run --no-sync \
  python complete_fineweb_first_pass.py \
  --parent /path/to/ticket020/independent-v1 \
  --output /path/to/ticket020/independent-first-pass-v1 \
  --wandb-mode offline
```

After completion, `report_fineweb_continuation.py --run <continuation-directory>
--output <new-report-directory>` audits raw evaluation arithmetic, earliest LM
minimum/ties, retained diagnostic patience, each seeded target window, unique
first-pass coverage, exact partial normalization and immutable parent lineage.
It also checks the final optimizer state and every logged learning rate.
It exports complete scalar trajectories and standalone plots separately from
the original report. Its selection audit reproduces the original study's
step-400 minimum and diagnostic stop, and rejects a substituted step-300 result.

The new CPU continuation fixture verifies exact resumed Adam/cosine gates
against uninterrupted execution, unseen-only exposure, partial-window target
normalization, restored RNG, retained plateau evidence and identity rejection.
The original study's unrelated verification is not repeated.

The [checkpoint gate analysis](gate-movement/README.md) compares initialization,
step 400 and step 956 in the same original SVD coordinates. It finds mostly
small adjustments near 1 with a sparse suppression tail, rather than binary
masks: no final gate is below 0.1.
