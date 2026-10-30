# Strict controls on the fresh 1.7B basis

**DO NOT MERGE — original required CE verification remains failed.**
Scientific acceptance is false; this verdict accepts one strict control launch.

**Accepted under root delegation:** root or preparation may launch the exact
command once, after live physical occupancy and existing-lease checks on
B2 GPU1, UUID `GPU-78f61f97-3526-216d-f682-95adf299afe8`.

```sh
bash /millcreek/home/sunil/nyu-artifacts/science-dl/scaling/preparation/fp64-strict-controls-review-r1/run-1.7B-strict.sh
```

The [84-factor source/architecture review](fp64-factor-basis-review-r1.md) already
verified this new basis. Its manifest, actual-model CPU result, preparation
completion and independent review hashes match the plan. No factor rebuild,
second model identity pass or broad test rerun was needed for this launch review.

All 210 read-only sealed source hashes verify. Only the already reviewed
preparation helper and preparation test differ from the earlier control source;
control, scorer, loss, loader and precision behavior are unchanged. The fixture
bundle differs only in `model_identity_sha256` and its derived `identity_sha256`.
Every example, role, task, protocol, candidate and numerical fixture is identical.
Token-audit and numerical-batch files are byte-identical to the original fixtures.
The same seven forms cover eight tasks and 40 scored rows per form.

The shell command and its input hashes match the plan exactly. It omits
`--collect-ce-violations`, so the reviewed default stops on any required CE
failure. Source-repeat/zero LoRA exact identity, source-relative output floor
`1e-4`, factorized/dense output floor `1e-5`, CE/primary floors `1e-4`,
finiteness, prediction agreement and frozen/state checks all remain active.
Near-open forms retain their role as intentional initialization effects.
The original strict allclose flags remain recorded separately.

Execution uses FP32 models/factors, eager attention, TF32 disabled, deterministic
CUBLAS settings and the existing runtime with `uv --no-sync`. Source and runtime
remain immutable. The output and console are fresh; the wrapper prevents console
overwrite and the maintained runner rejects an existing output directory.
Available NFS space exceeds the required 8 GiB output admission plus 10 GiB reserve.
The existing device lease was released at review; the launcher must recheck it
and live physical occupancy immediately before this single launch.

The [machine verdict](fp64-strict-launch-r1.json) records all identities and the
parsed command/environment. Plan SHA-256:
`cf4fa77a2b44a81f2c9e6c508571669f01ac007101e3f3276cebf880deb5d78f`.
Script SHA-256:
`50e41ee91cdfbe408b9e0f8207631dd56d4a36abb38aecb5f4dfcf831e095bb6`.
Bundle SHA-256:
`7b47e0663422345b0e9256824817338af26eef16e7b521e0f834b6267403d8cc`.
Shared verdict: `scaling/audit/review-v12/`.

Preserve the old basis and failed evidence. No automatic retry, tolerance waiver,
fitting, 4B work, additional allocation or scientific acceptance artifact is
authorized. Passing actual results require a separate evidence review.
