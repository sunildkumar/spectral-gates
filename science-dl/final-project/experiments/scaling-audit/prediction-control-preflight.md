# Prediction controls and fitting qualification preflight

The subsequent [exact r2 launch review](prediction-control-launch-r2.md)
completes the source/command handoff. The original CPU preflight follows.

**CPU implementation review: accepted with stated limitations. Exact GPU launch
review: pending the authors' published source/command/input/output seal.**
This is not a measured failure or a hold for owner permission. Root may complete
the routine source/plan handoff without expanding the scientific scope.

The auditor froze a CPU-only review snapshot of the lead/preparer changes over
sealed `b854bd5`, rather than testing files while their authors edited them.
Its file-by-file provenance and test logs are published under
`/millcreek/home/sunil/nyu-artifacts/science-dl/scaling/audit/review-v4/`.
The snapshot is evidence for review, not an approved GPU execution directory.

## Verified implementation

**61 tests and 6 subtests passed in 37.59 seconds**, using the approved PEFT-enabled
runtime read-only, hidden CUDA and NFS cache/temp/output paths. Focused coverage:

- Seven phased forms across the MLP and actual tiny-attention Qwen fixtures,
  all eight maintained scorers, finite retained outputs and immutable original
  state. Deliberately changed backbone, nonfinite output, wrong token identity,
  incomplete groups/roles, altered masks/counts and changed source seals reject.
- Near-open effects remain intentional measurements; source repeat and LoRA
  zero-update identity are exact controls. TruthfulQA MC2 remains separate from
  pointwise supervised CE. No optimizer or scientific acceptance file is created.
- Inactive spectral handles release retired factor modules. Tokenizer identity
  reaches the shared collator without changing the encoded inputs/masks.
- Each method's larger-identity CPU training/recovery fixture preserves
  tokenization, optimizer/exposure/selection/patience/RNG and selected snapshots.
  Corrupted exposure fails the extended recovery check.
- Qualification-plan preparation keeps effective batch 128, three updates per
  job and one replay update, CounterFact/FEVER fitting and four declared
  selection groups. Missing/unaccepted numerical evidence prevents plan freeze.

These are targeted implementation checks, not proof of real-model memory,
throughput, learning, selected reload or resumed GPU execution.

## Actual 1.7B fixture and tokenizer replay

Independently resolved the exact frozen declarations against the replayed 022
contract and loaded the real pinned tokenizer through the updated bound loader.
Observed:

| Item | Result |
| --- | --- |
| Model revision | `ea980cb0a6c2ae4b936e82123acc929f1cec04c1` |
| Eight-task coverage | Four complete selection groups per task |
| Evaluated task rows per form | 40, including 12 CounterFact paraphrase rows |
| Encoding audit | 174 supervised/scorer continuations; maximum length 191 |
| Numerical batches | `1×10`, `1×22`, `1×29`, `3×29` |
| Numerical target counts | `1, 1, 1, 3`; no truncation |
| TruthfulQA | Four MC2 rows; 31 separate pointwise supervised rows |
| Bundle canonical identity | `213751578299d3dad163d849a8b223280fe725ceb0502373fa1f5187d5611a75` |
| Auditor bundle byte hash | `95368c5b154d8d7e79669fcc146978f81bc8182932d17142c986c3d864711793` |

The auditor's bundle is retained on NFS for comparison with the preparer's
published bundle. Identical task names/counts alone are not the identity check.
The shared Bios input/group caveat remains; task groups are not independent
scientific replications. These short controls do not qualify the supported
2048-token shape.

## Exact next execution handoff

The reviewed order is source, source repeat, dense SVD, factorized all-open,
independent near-open, cutoff near-open and maintained PEFT LoRA zero-update.
That is seven forms, 56 task-scorer calls covering 280 row scores, plus the
declared numerical batches, **zero optimizer updates and no assessment**.

The root-reviewed command must bind the new combined source manifest (including
the factor-lifetime and tokenizer fixes), model manifest, frozen fixture bundle,
read-only runtime, shared lease root, unique output directory and newly allocated
HOST+UUID. Use the wrapper's existing lease/hardware checks. Prior diagnostic
leases being released does not itself allocate a device.
Each hardware class also needs its existing host-runtime identity checked;
shared NFS does not make `/tmp` shared between B1 and B2.

For CPU fixture freezing, use the new bound tokenizer loader or explicitly bind
the actual preparation cache and verify the resulting token audit. The current
freeze helper uses `AutoTokenizer.from_pretrained` directly; its exact environment
therefore matters. The auditor's replay used `qg.load_tokenizer(spec=spec)`.
The GPU run path already uses the bound model/tokenizer loader.

After real controls, independently review actual prediction/CE differences and
strict flags before issuing an immutable roundoff-acceptance artifact tied to
the exact model/factors and raw control evidence. The wrapper correctly leaves
`accepted_roundoff=false`. No training plan may bypass that prerequisite.

Then review the separate two-task × three-method × two-microbatch × two-GPU-class
qualification: 24 jobs, 72 fitting updates and 24 replay updates per size.
Require fresh model/method starts, actual and padded token counts, longest
observed fitting row plus 2048-token stress shape, device coherence through
reload/resume, all-target finite learning and measured overhead/throughput.
No physical allocation or training launch is approved by these counts.

The completed 0.6B diagnostic need not be rerun merely because fixture/CI code
changes. Review changed production bytes and revalidate affected paths; preserve
the accepted original diagnostic's source identity.
