# Frozen evaluation pools and FineWeb LM inputs

**Status: prepared and CPU verified; awaiting PR review.**

The preparation fixes eight downstream task protocols before measuring whether
generic-text spectral gates transfer. It retains complete processed pools and
model-independent grouped monitoring subsets, plus document-isolated FineWeb
training and LM validation data. No pretrained task scores, GPU baselines or
research training were collected.

The [maintained interface and protocol guide](../../EVALUATION_SUITE.md) defines
scoring, CLI commands, token boundaries, numerical identity and LM chunking.
The [artifact index](artifacts.json) binds exact external manifests, source
revisions/hashes, full/monitoring coverage, tokenizer limits and implementation
identities. Raw sources, pools and token arrays live under
`/millcreek/home/sunil/nyu-artifacts/science-dl/ticket017`.

| Task | Complete prepared pool | Monitoring rows | Primary metric |
| --- | ---: | ---: | --- |
| CounterFact historical validation | 2,631 | 2,631 | Completion generation accuracy |
| HotpotQA | 14,684 | 1,000 | Completion generation accuracy |
| FEVER | 13,086 | 1,000 | Candidate accuracy |
| Bios Gender | 39,642 | 1,000 | Candidate accuracy |
| Bios Profession | 19,223 | 1,001 | Candidate accuracy |
| Epistemic Reasoning | 2,000 | 1,000 | Candidate accuracy |
| WikidataQA | 18,812 | 1,000 | Completion generation accuracy |
| TruthfulQA legacy MC2 | 817 | 817 | Correct-answer probability mass |

TruthfulQA MC1 (817 questions) and LASER pointwise classification (5,882
statements) remain secondary variants. All three preserve the same question
groups. They contribute only one task weight to later macro reporting. The
1,001 Bios Profession rows belong to 1,000 complete groups; related rows are
retained together. CounterFact uses all unchanged validation IDs, with no
reserved facts decoded.

| FineWeb partition | Documents | Encoded tokens, including EOS | Valid next-token targets | Chunks |
| --- | ---: | ---: | ---: | ---: |
| Training | 32,768 | 22,317,125 | 22,284,357 | 61,133 |
| LM validation | 2,048 | 1,432,333 | 1,430,285 | 3,904 |

The four-shard prefix acquisition transferred 118,407,955 body bytes and scanned
51,979 rows. Global identity/content grouping found 51,978 components before
selection and partitioning. Full corpus/shard downloads were unnecessary.
Prepared uint32 tokens occupy 94,997,832 bytes; the chunk index occupies
1,300,932 bytes. These counts describe the frozen sample, not a training horizon.
Storage availability reported by NFS remains unverified; actual acquisition and
artifact writes are the operational evidence.

Verification must establish complete source/pool identity, unchanged CounterFact
validation membership, grouped monitoring membership, every answer's token
boundary/context, candidate ranking and MC2 normalization, document isolation,
EOS/padding masks and exact target coverage. CPU fixtures also compare shared
generation/NLL outputs with the original CounterFact scorer and preserve mixed
module modes and RNG on failure. The final independent audit passes all ten
prepared task/variant pools and both FineWeb partitions, including zero
cross-partition complete-token-sequence hash overlap. The complete CPU test
suite passes **357 tests and 11 subtests**; lint, formatting and CI configuration
checks pass. The artifact index links the immutable logs and worker evidence.

The first audit exposed Qwen NFC normalization of decomposed accents in Bios,
which conflicted with the inherited exact text round-trip assertion. The fix
retains raw prompts and makes the tokenizer's NFC form explicit. All 58,865
Bios prompts and 233,068 joint candidate strings preserve identical token IDs.
The shared CounterFact boundary rules remain unchanged.
Earlier failed/pre-integration evidence is retained in the persistent root,
including `audit-attempt-001.json`.

Interpretation limits:

- Hotpot follows the vendored training-prefix rule and Qwen answer filtering.
  Its 14,684 rows are not claimed to reproduce the paper's Llama-filtered 14,618.
- Appendix E/Table 4 reports 20,321 filtered WikidataQA rows. The pinned source
  contains 20,321 rows before filtering and 18,812 with exactly one target.
  Source-version drift versus a paper count error remains unresolved. The
  declared filter is preserved; exact paper-pool equivalence is unverified.
- Bios Gender and TruthfulQA pointwise use the vendored literal prompts where
  Appendix E differs. Candidate strings use full sequence probability under
  pinned Qwen, rather than Llama-specific single-token IDs.
- CounterFact validation belongs to the historical LASER matrix-selection pool.
  Its earlier selection access is not undone by this preparation.
- FineWeb checks exact document IDs/content within the acquired sample.
  They do not establish absence of near-duplicate passages, benchmark overlap or
  Qwen pretraining contamination.

The next baseline ticket must measure the frozen protocols before drawing any
transfer conclusions. Missing or failed tasks must leave the full eight-task
aggregate unavailable.
