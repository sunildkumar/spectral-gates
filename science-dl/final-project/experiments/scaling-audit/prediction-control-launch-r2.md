# Exact 1.7B prediction-control launch verdict

**Accepted with stated limitations for the exact control-only 1.7B launch.**
No additional source or plan blocker was found. Root may allocate the declared
B2 GPU after its live occupancy/lease checks and run the reviewed script.
This verdict covers seven forms, eight selection scorers and zero optimizer
updates. It does not approve the separate 4B script, fitting, campaign expansion,
scientific roundoff acceptance or PR merging.
Root subsequently launched this exact job as PID `3583318`; the auditor
performed CPU-only review and launched no duplicate.

| Reviewed identity | Verified SHA256 |
| --- | --- |
| `control-review-r2/plan.json` | `404750937b10c9802e596731fc686d52558483c8d5a2332a12a87fc231828661` |
| `phased-controls-r2/source-manifest.json` | `b8a050ee341bab429e310fb648dc122b54744d3bab19d3ee897f2df720b2921e` |
| `control-review-r2/run-1.7B.sh` | `6e3f1742c116adc25fcfcd92a957500d84a8e925c3adb35cf596cf91187eab0d` |
| 1.7B model manifest | `4ca8878d57aaa5473c5329dd9be6c378a2f6ffabd90902a625f9c0f50cc37555` |
| Frozen fixture bundle | `95368c5b154d8d7e79669fcc146978f81bc8182932d17142c986c3d864711793` |

Verified all **210 sealed files**, both implementation heads (lead `58f68f0`,
preparation `1176a49`), input hashes and runtime markers. The fixture bundle is
byte-identical to the independent actual-tokenizer replay. Parsed script argv,
environment and console redirection agree exactly with the plan.

The reviewed changes from the earlier 61-test CPU copy are bounded:

- Fixture freezing now calls the bound `qg.load_tokenizer`, closing the earlier
  direct-tokenizer cache-selection caveat.
- Dense SVD reconstruction uses FP32 multiplication on the execution device,
  one matrix at a time, then stores the result on CPU before full-form placement.
  Scratch tensors are released per matrix. This matches the original floor's
  dense arithmetic while avoiding simultaneous full GPU model forms.
- Peak-memory measurement now includes dense materialization.
- Shared-worker changes are formatting-only, verified by identical Python ASTs.
  The additional standalone numerical-floor script is not invoked by this job.

Independently verified the final source's production-Python equivalence to the
attested **28-passing-test** composed candidate and checked its original log hash.
The actual factor-lifetime and tokenizer-binding fixes match the independently
reviewed CPU bytes. No broad tests or completed diagnostics were rerun.

Exact command, for root after allocation:

```sh
bash /millcreek/home/sunil/nyu-artifacts/science-dl/scaling/preparation/control-review-r2/run-1.7B.sh
```

Declared device: `bumbershoot2`,
`GPU-78f61f97-3526-216d-f682-95adf299afe8`, process-local `cuda:0`.
Output:
`/millcreek/home/sunil/nyu-artifacts/science-dl/scaling/preparation/1.7B/prediction-controls-4090-r1`.
The script uses the admitted read-only runtime, `--no-sync`, offline immutable
inputs, NFS cache/temp/output, no-clobber console and existing lease/hardware
checks. The 4B command is prepared separately and has no follow-on authorization.

Required failures must retain raw measurements and stop. Actual per-form memory,
prediction/count identity, CE differences, finite state and restored backbone
integrity remain the next evidence to review. `accepted_roundoff=false` must
remain until independent scientific acceptance; no acceptance artifact or
training qualification is inferred from this launch verdict.

Machine-readable proof: [prediction-control-launch-r2.json](prediction-control-launch-r2.json).
Shared audit evidence:
`/millcreek/home/sunil/nyu-artifacts/science-dl/scaling/audit/review-v5/`.
