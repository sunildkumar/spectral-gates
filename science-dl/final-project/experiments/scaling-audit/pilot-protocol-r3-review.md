# Pilot protocol revision3 review

Revision 3 resolves the earlier rate/warmup/parameterization inconsistencies.
Its model/source/evidence hashes and prospective protocol pass review; no pilot
execution is approved. Qualification and final placement remain pending.

The original fixed grids are restored: independent/cutoff each
`[0.1,0.3,1.0]`, LoRA `[0.0001,0.0003,0.001]`, with cosine/Adam and warmup 0.
Each task/method selects its own winner; shared lists do not force a shared LR.
The corrected bounded-cutoff logit chain rule and sensitivity arithmetic verify.
No claimed sensitivity establishes an optimal LR or matched Adam dynamics.
Earlier preparation revisions remain preserved as superseded metadata.

The auditor independently recomputed all 288 expected run configurations across
four mutually exclusive 72-candidate placement inputs. Their saved preview
digests match, including warmup 0, rates, seeds, accumulation/effective 128 and
half-epoch ceilings. The new basis/source/runtime, complete selection roles,
no-assessment policy and bounded 325 audit identities remain unchanged.
No model load, retokenization scan or final queue was needed for this check.

The final resource declaration still needs to distinguish 3,069 fresh main
updates from 72 existing-worker recovery updates: 3,141 total if behavior is
unchanged. It must also disclose the default 2,384,100 full-fitting diagnostic
forward examples or freeze an explicit supported diagnostic prefix. These are
resource/configuration decisions separate from the full-selection requirement
and do not change the fresh training bound. They do not hold up healthy
qualification or CPU proposal preparation.

[Machine review](pilot-protocol-r3-review.json) binds proposal SHA-256
`0851993a7e22fe2261f84d3685f2b9a59fe15b89c0bacbd840395502317d8ab3`,
canonical identity, reader/source and all matched preview digests. Shared
evidence: `scaling/audit/review-v26/`. The
[earlier findings](pilot-proposal-review-r1.md) retain their original scope.

Final execution requires completed actual qualification, a measured hardware/
microbatch choice, resolved cost/configuration declarations and one exact
root-reviewed plan. The old proposal and all provisional variants remain
non-executable inputs; no pilot or full-fit launch follows from this review.
