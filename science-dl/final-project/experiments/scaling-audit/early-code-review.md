# Early model-binding and regression-harness review

Historical snapshot: the findings below were corrected and independently
rechecked in the [bounded regression launch review](regression-launch-review.md).
The original measurements and verdict are retained here.

**DO NOT MERGE — required verification failed.** Three deliberately invalid CPU
evidence fixtures were accepted by the in-progress implementation. These are
measured acceptance gaps, separate from unverified future qualification/fit rows.
This review does not label those future experiments as failed.

Verdict: **blocking final harness acceptance before GPU allocation**. Preparation
and bounded CPU fixes may proceed. No peer source was modified.

Reviewed uncommitted source from the lead's worktree was frozen before probing.
Byte hashes and probe results are in [early-code-probes.json](early-code-probes.json);
the exact frozen code, reproduction script and raw comparator reports are under
`/millcreek/home/sunil/nyu-artifacts/science-dl/scaling/audit/review-v2/`.
These hashes identify the reviewed snapshot, not a published implementation commit.

| Finding | Expected | Observed | Required next action |
| --- | --- | --- | --- |
| Model-file coverage | Reject an incomplete file inventory even if every listed byte hash is valid. | `load_spec` accepts one `config.json` listed three times as config/tokenizer/weights. The new loader checks listed filenames against cache paths but does not require coverage of the files it subsequently loads. | Require distinct appropriate file roles and complete resolved config/tokenizer/weight coverage; for sharded models include index and every referenced shard. Test missing actual weights/tokenizer and wrong-role/duplicate entries. |
| Selected checkpoint reload | Re-evaluated selected loss/primary must agree with the recorded selected event. | Comparator accepts old/new selected reload loss `999` when recorded selection CE is `2`, because it checks old/new agreement without an internal selected-event check. | Save the selected event's actual outputs/loss and compare reload against it, plus recorded selection metrics. Inject corrupt selected reload and require rejection. |
| Gradient evidence completeness | Three updates must produce three gradient observations, with the resumed suffix matching. | Both old/new runs with empty full/resumed gradient lists pass; `all([])` marks them finite. | Require exact update/gradient counts and nonempty tensors before finiteness/parity checks. Validate per-target coverage from the installed manifest. |

The frozen harness's own tiny-fixture test also failed for both gate families
against the historical shared trainer. The only failed comparator fields were
`old/resume/patience/anchor_examples` and
`new/resume/patience/anchor_examples`. `Capture(stop=1)` sets
`should_training_stop`, which deliberately triggers a final off-cadence
validation at step 1. Its synthetic score is 0.5, while the uninterrupted run's
first 0.5 occurs at step 2, so the meaningful-gain anchors differ. This is a
diagnostic-fixture defect, not evidence of a Trainer resume bug.

For a matched interruption, resume a copied checkpoint from the uninterrupted
run, or interrupt after its save without invoking normal final validation.
Keep the saved history frozen and relocate it as already planned. Do not change
the trainer's correct final-validation behavior to make the fixture agree.
The LoRA tiny-fixture test additionally fails because its one-argument
`install_lora` monkeypatch rejects checkpoint reload's `require_pinned_shapes`
keyword; the fixture wrapper must forward supported keyword arguments.
The CPU run retained all three failures in `harness-tests.log`.

## Additional regression coverage required

The reviewed sample always calls `qg.load_pretrained()` and invokes
`install_factors`/`install_lora` without a prepared model specification. This is
useful legacy-path regression, but does not exercise the new configured loader,
manifest validation or specification-bound adapter codec used by the scaling
campaign. Add a configured 0.6B invocation against the same frozen old reference,
or an equivalent explicit fixture that exercises the actual production path.
Retain the legacy invocation if legacy compatibility is a separate requirement.

The fixture's score schedule is synthetic and patience is set to ten epochs for
three updates. It can compare selection bookkeeping but cannot establish score
plateau/grace behavior or real task scorer fidelity. Existing CPU stopping tests
remain evidence for the former; 028's task/scorer fixtures must cover the latter.
Do not describe this one fixture as establishing every selection-policy behavior.

## File identity and execution placement

The cache-path comparison added after the initial review improves binding of
listed files. It does not close missing-file coverage by itself. Preparation
already records snapshot filenames rather than blob names; keep these logical
filenames when resolving symlink-backed HF cache files.

Published config bytes and resolved FP32/use-cache-disabled configuration have
different roles and should both remain recorded. Normalizing resolved metadata
must not replace the original file hash or mask architectural differences.

Preparation's 4B estimate of 18.92 GB live factorized frozen tensors assumes
replaced originals remain on CPU, with additional activation/state headroom
still unmeasured. Installing factors while the model is on CPU and then moving
only installed modules can preserve this placement. However, `handle.restore()`
then replaces GPU factorized modules with CPU originals: any subsequent base
assessment, fresh installation or selected/resumed reload must explicitly
restore coherent device placement. Review the entire restore/reinstall path,
not only the initial forward memory. Qualify phased source/dense/factorized
controls without retaining all GPU forms. This is a bounded execution proposal,
not proven 4B feasibility or an authorization to adopt BF16.
