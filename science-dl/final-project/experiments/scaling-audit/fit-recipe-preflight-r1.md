# Fit, recovery and shape recipe preflight

**DO NOT MERGE — original numerical failures remain preserved; new-basis
acceptance and actual training qualification are pending.**
The targeted source and recipe review passes with the limits below. It grants
no GPU qualification or fitting launch.

The fresh settings bind the reviewed 1.7B manifest and require its own
`scientific-numerical-acceptance-v2.json`. The generator rejects a missing or false
acceptance and requires the exact factor path/hash mapping before freezing
plans. Settings and recipe canonical identities, input references, all 203 worker
source hashes and all 203 generator source hashes verify. The generator differs
only in its preparation script and focused test; worker production code is
unchanged. Actual Torch-distribution provenance records the core runtime
separately from `/tmp/ticket024-peft-test`.

The fixture payload is identical to the previously reviewed recipe. CounterFact
and FEVER each run independent, cutoff and LoRA configurations. Microbatch 1 with
accumulation 128 and microbatch 2 with accumulation 64 share effective batch 128,
fixed data order, seed/settings and exposure on each hardware class. Four proposed
workers contain six jobs each: 72 training updates plus 24 portable replay
updates, with 72 separate forward/backward shape probes. No assessment is accessed.
These are declared qualification fixtures, not selected full-fit learning rates.

The reviewed worker checks finite losses/parameters, actual adapter movement,
optimizer-only adapter membership, frozen weights, exact committed exposure and
selected reload. LoRA requires B learning and subsequent A learning. Recovery
relocates a complete saved checkpoint, replays one next update and compares
parameters/optimizer within the declared `1e-6`, plus scheduler, cursor, exposure,
selection, patience, RNG, selected snapshot and tokenization state. CPU dense
originals and registered execution-device coherence are checked at installation,
selected reload and resume.

The real longest fitting row remains `bios_gender:dev:4914`, 297 tokens. Shape
probes retain raw tensors and separately right-pad it to 2048 with zero attention
and ignored labels. They check unchanged valid/target counts and CE difference
at most `1e-4`; the stress shape does not alter data or claim an observed 2048-token
example. Each microbatch has its own explicit job, avoiding an inference that a
doubled-memory estimate alone establishes feasibility.

All five shell-script hashes and syntax checks pass. Final plans do not yet
exist. Scripts execute immutable source with the existing runtime, explicit plan
approval and shared hardware/lease checks. Exact frozen plan identities, live
resource allocations, empirical memory/throughput and actual replay remain
separate gates after legitimate numerical acceptance. Preserve any failed
shape or OOM evidence without silent truncation, precision changes or retry.

The [machine review](fit-recipe-preflight-r1.json) records exact settings, recipe,
worker and generator identities. Shared evidence:
`/millcreek/home/sunil/nyu-artifacts/science-dl/scaling/audit/review-v14/`.
This review used source inspection, hash/identity comparisons and shell syntax
checks; it repeated no broad suite, tokenizer scan or GPU work.
