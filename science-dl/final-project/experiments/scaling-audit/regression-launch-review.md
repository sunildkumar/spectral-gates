# Bounded 0.6B regression launch review

**Verdict: accepted with stated limitations for the bounded actual 0.6B GPU
regression launch.** The earlier loader/harness findings are resolved in sealed
source `b854bd52f2a86426e14eb2ed2e1c50f88b001ef4`. This verdict permits root to
launch the reviewed diagnostic after its current occupancy/lease checks. It is
not acceptance of actual regression results, larger-model qualification, pilots,
full fits, campaign expansion or merging either PR.

Reviewed plan:
`/millcreek/home/sunil/nyu-artifacts/science-dl/scaling/regression/review-r1/plan.json`,
identity `c7c538de1c28d6c72f1a175ec4fc4070a88a09bccf793b9a974b9d22718c72ae`.
The source manifest hash is
`2d9a7a8439bcfb9e38b9171b4618bf04cbcf4d91f540d67fcd182037aa53430c`.
Current PR head `7f9c4b4` changes CI/test dependency routing; this launch continues
to use the reviewed sealed `b854bd5` runtime rather than mutable worktree files.

## Expected, observed and next action

| Check | Observed evidence | Verdict / next action |
| --- | --- | --- |
| Missing tokenizer/weight coverage | The original malformed file inventory is now rejected with `Incomplete or duplicate loaded model/tokenizer files`. Complete names/roles, snapshot membership, weight index/shard coverage and actual cache-path binding are implemented. | Accepted for this launch; actual manifest loading also occurs in the diagnostic. |
| Selected checkpoint reload | Corrupting both archives to selected reload CE `999` versus recorded CE `2` fails both internal `selected-reload-ce` checks. | Earlier acceptance gap closed. |
| Gradient completeness | Empty full/resumed gradient lists fail both `finite-gradients` checks; a valid control passes. The comparator requires three complete full observations and two resumed observations. | Earlier acceptance gap closed. |
| Save-time interruption and configured path | All 14 corrected focused CPU tests passed in 53.00 seconds, including each method's relocated resume and configured-spec forwarding. Interruption now raises after complete checkpoint save, without off-cadence final validation. | Earlier fixture gaps closed; actual 0.6B comparison remains to run. |
| Launch provenance | Both source seals and all seven declared launch-input hashes matched independently. `run.sh` supplies `--model-spec` only for the new source and preserves the old legacy reference. | Accepted for the exact reviewed launch inputs. |
| Bounded work and allocation | Six sequential samples, each three full plus one interrupted plus two resumed updates: 36 diagnostic optimizer updates total, five fixed text fixtures, no benchmark assessment. B2 host and one UUID are checked by the launcher; existing lease and unique output preserve failures. | Root may launch on its reserved `GPU-e2e1e952-fb87-773e-ce18-ef4b1fe0acb6` after live occupancy checks. Auditor has launched nothing. |

Independent probe details and launch-input byte identities are in
[regression-launch-probes.json](regression-launch-probes.json). Raw logs, the
reproduction script and deliberately corrupted comparator archives are published
under `/millcreek/home/sunil/nyu-artifacts/science-dl/scaling/audit/review-v3/`.
The focused tests were extracted from committed `7f9c4b4` and imported the sealed
`b854bd5` source with its own vendored LASER path. An initial test collection
attempt omitted that vendor search path; its import error is retained separately.
No environment synchronization, GPU probe or research fit was performed.

## Limits and continuing gates

The synthetic score schedule and ten-epoch patience prevent this short fixture
from proving actual task-scoring fidelity, campaign stopping behavior or
full-training equivalence. Historical CPU stopping tests and 028's real-task
qualification remain separate evidence. Production batch 128 is unchanged;
diagnostic effective batch 3 deliberately exercises unequal partial windows.
Passing this launch review cannot substitute for its eventual raw GPU results.

CPU-original offload is not used by this 0.6B diagnostic and remains unqualified
for larger-model execution. The corrected factor codec explicitly moves loaded
gated modules to the declared execution device, while restored originals remain
on CPU; base assessment explicitly moves the restored model back to GPU.
Actual GPU qualification must still check selected reload, interrupted resume,
frozen hashes and coherent devices, plus whether the restored dense 4B form fits
during base assessment. Numerical source/dense/factorized controls and measured
memory cannot be inferred from these CPU tests.

All 48 future full-fit rows remain pending evidence. No negative scientific
result or failed campaign fit is asserted by their pending status.
