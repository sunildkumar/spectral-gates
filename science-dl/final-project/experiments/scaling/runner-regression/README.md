# Bounded actual-model implementation regression

The manifest-configured implementation reproduced the reviewed implementation
on the pinned Qwen3-0.6B Base checkpoint for all three adaptation methods. Every
recorded comparison was exact, including initial outputs/losses/counts, gradients,
real updates, selected reload and relocated resume.

| Method | Checks | Failed | Nonexact flags | Maximum tensor difference |
| --- | ---: | ---: | ---: | ---: |
| Independent gates | 6,698 | 0 | 0 | 0 |
| Cutoff gates | 6,698 | 0 | 0 | 0 |
| Rank-one PEFT LoRA | 8,042 | 0 | 0 | 0 |

The executed sources were reviewed base `305b2318f8255cb8fa0126e8771cf1e151cf4029`
and manifest implementation `b854bd52f2a86426e14eb2ed2e1c50f88b001ef4`.
Five fixed diagnostic text fixtures exercised answer-only masking, unequal
lengths, padding, a partial accumulation window and an epoch boundary. Six
old/new samples each performed three reference updates, one interrupted update
and two resumed updates: **36 diagnostic optimizer steps**, with no benchmark
assessment or research fit. Validation used a controlled primary-score sequence
and actual answer CE; these results do not estimate task performance.

[Artifact identities](artifacts.json) bind the original raw archives, complete
source/input manifests, exact launcher plan and independent review. Raw
measurements and original equality/tolerance flags remain on shared NFS.
Later tokenizer-provenance, factor-lifetime and qualification extensions have
different source identities and need their own review/qualification; these
measurements are not relabeled as having executed later code. This bounded
regression establishes neither full-training equivalence nor larger-model
readiness.
