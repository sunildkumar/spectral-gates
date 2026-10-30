# Fresh 4B preparation identity review

The new 4B basis passes independent preparation identity review. All 108 new
factor files and tensor hashes, rank 2560 layouts, finite FP32 storage and
source-weight digests verify directly against the pinned snapshot and original
provenance. Maximum recorded FP32 reconstruction residual is
`4.0085271280076995e-7`, below the unchanged `1e-5` guard.

New basis identity:
`529d3e42e24332d3f232eea50a31d1786a59b7c3991691fafb6ff1f09adadb98`.
Manifest SHA-256:
`d04528b1c10d3f6b40e2c2282129043cdfabdd99935d58f328bf256a1e63f720`.
All nonfactor manifest fields are identical to the original 4B manifest.

The maintained actual-model CPU verifier passes all 108 targets on the pinned
Qwen3ForCausalLM/Qwen2Tokenizer, with 4,022,468,096 model parameters,
276,480 independent gates, 108 cutoffs and 1,327,104 rank-one LoRA parameters.
The auditor verified that result/log and all11 completion-bound evidence
references, without repeating the model load or full-matrix reconstruction.

Preparation's bound preservation record reports all 108 original factor hashes
unchanged. The auditor checked that record, original/new nonfactor equality and
each new source digest directly; the preparer's original-file rehash was not
repeated. The old basis and its historical failures remain intact.

One eight-thread CPU FP64-SVD/FP32-storage build completed in 2111.63 seconds,
with 1770.45 seconds summed per-matrix preparation cost. The latter includes cast,
guard/provenance and checkpoint work, not an isolated SVD-kernel measurement.
No retry, GPU work, optimizer update or shared-runtime mutation occurred.

[Machine evidence](fp64-4B-factor-basis-review-r1.json) retains every target's
source/factor hashes and bound CPU verification/preservation records. Shared
review: `scaling/audit/review-v25/`.

This establishes preparation identity only. `accepted_roundoff=false`.
No 4B model-output/CE/prediction/initialization/learning/recovery/shape acceptance
or GPU allocation is issued. A separate strict seven-form proposal and exact
root allocation are required before any 4B GPU run.
