# Independent first-pass continuation

**Status: running on GPU 0; final verification pending; PR remains draft.** The original
completed two-formulation study and its results are retained separately.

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

Tracking is a separate **offline** W&B run `pxajhajw` with local scalar/config
records. Automatic approval review rejected online launch because it did not
accept the delegated instruction as trusted authorization to export private
experiment configuration and metrics to CoreWeave. The source chat confirms
the owner's continuation request; the safer offline alternative was used.
No automatic synchronization is performed. The launch record retains the
rejection reason and actual command:
`/millcreek/home/sunil/nyu-artifacts/science-dl/ticket020/independent-first-pass-launch-v1.json`.

Reproduce from `science-dl/final-project` using the existing general environment,
tracking environment file and cache settings described in the
[runner guide](../../FINEWEB_GATE_TRAINING.md):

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
It exports complete scalar trajectories and standalone plots separately from
the original report. Its selection audit reproduces the original study's
step-400 minimum and diagnostic stop, and rejects a substituted step-300 result.

The new CPU continuation fixture verifies exact resumed Adam/cosine gates
against uninterrupted execution, unseen-only exposure, partial-window target
normalization, restored RNG, retained plateau evidence and identity rejection.
The original study's unrelated verification is not repeated.
