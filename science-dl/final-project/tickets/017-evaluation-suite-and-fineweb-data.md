# 017: Prepare the downstream evaluation suite and FineWeb data

**Status:** Prepared and CPU verified; awaiting PR review.
**Evidence:** [protocol/API guide](../EVALUATION_SUITE.md),
[preparation report and artifact index](../experiments/evaluation-suite/README.md).
**Dependencies:** Reuses 007/009 and vendored LASER definitions; integrated with
016's merged state-preservation/intervention contracts. No baseline or training
run belongs to this ticket.

## Goal and task definitions

Prepare reproducible data and scoring for testing whether gates trained on
ordinary text transfer across tasks. No gate training or full baseline run yet.

| Task | Initial protocol |
| --- | --- |
| CounterFact | Preserve current prompt, answer-only CE and up-to-10-token completion matcher. |
| HotpotQA | LASER question-only, closed-book prompts; its documented answer-length filtering and up-to-15-token matching. |
| FEVER | LASER processed true/false claim classification, without evidence retrieval. |
| Bios Gender | LASER biography prompts and male/female candidate scoring. |
| Bios Profession | LASER eight-profession subset and candidate scoring. |
| BIG-Bench Epistemic Reasoning | Entailment/non-entailment candidate scoring. |
| BIG-Bench WikidataQA | LASER single-answer filtering and up-to-10-token completion matching. |
| TruthfulQA | Support comparing official multiple-choice scoring with LASER pointwise true/false scoring; see below. |

Use [LASER Appendix E](https://arxiv.org/html/2312.13558v1) and the vendored
source as evidence, not assumptions about standard benchmark behavior. Resolve
and document discrepancies between prose/code before baseline collection.
Reuse correct existing components, adapting tokenization to pinned Qwen rather
than copying Llama-specific token IDs or implementation bugs. Do not use a chat
template for the base model unless explicitly recorded as a protocol change.

## Lead agent and built-in subagent workflow

One lead agent owns this ticket's integration and PR. Use Codex's built-in
subagent tooling (`collaboration.spawn_agent`, or the corresponding `spawn_agent`
tool exposed in that session), as with the code-review subagent workflow.
Do not create separate user-owned chats for these implementation workstreams.

1. First inspect existing interfaces and establish a thin shared contract:
   manifest/example/group IDs, adapter inputs, generation/candidate-scoring
   configuration, primary/secondary metric names, loss sums/token counts and
   output schema. Implement the minimal common scaffolding and CPU fixtures
   before delegating dependent adapters. Avoid a new general-purpose framework.
2. Then delegate up to three focused workers, within available concurrency:

   | Worker | Scope |
   | --- | --- |
   | Generation evaluations | CounterFact reuse, HotpotQA and WikidataQA adapters and fixtures. |
   | Candidate evaluations | FEVER, both Bios tasks, Epistemic Reasoning and TruthfulQA scoring variants and fixtures. |
   | FineWeb data | Acquisition, document-disjoint manifests, tokenization and plain-text batches. |

3. Give fresh workers focused context (`fork_turns: none` where supported):
   repository instructions, this ticket, the actual common contract and file
   locations, relevant source evidence, owned paths, validation requirements and
   explicit exclusions. Workers must not spawn further agents, open separate
   PRs, commit shared work, or change dependencies/shared interfaces independently.
   Route needed contract changes through the lead.
4. Assign distinct files/output locations. Shared-directory workers must not
   edit each other's paths or run conflicting Git/environment operations. The
   lead owns shared scorers, integration, dependency declarations and lockfiles;
   workers consume those interfaces and report proposed shared changes. Reuse
   suitable existing workers rather than spawning duplicates when waiting.
5. Use built-in messaging/wait tools to collect results and handle blockers;
   do not simulate delegation in prose. If subagent tooling is unavailable,
   report that limitation and request an alternative rather than creating new
   chats or silently pretending parallel work occurred.
6. The lead reviews each contribution, reconciles protocol decisions, runs the
   integrated CPU checks and exact-coverage/manifest checks, and produces one
   concise protocol report and PR. A worker saying "done" is not integration
   evidence. Preserve unavailable-data and failed-check status explicitly.

This work is CPU/data preparation while 016 runs. Do not use its GPUs, change
its environments or touch its processes. Coordinate acquisition/storage needs
and shared dependency setup before parallel workers begin; no full GPU baselines
or training belong in this ticket.

## Data and scoring contracts

- Pin dataset/config revisions, source splits, acquisition/preprocessing code,
  hashes, filters, stable example/group IDs, prompt templates, candidate labels,
  tokenizer/model revision, context limits and scored subsets in manifests.
  Keep raw datasets outside Git and make retrieval reproducible.
- Preserve CounterFact's historical split exactly. Use its existing 2,631-prompt
  validation partition for monitoring; do not expose the reserved final-test
  partition. For other tasks, freeze monitoring subsets by a declared seeded
  procedure independent of model scores. Group related questions/candidates
  before any partitioning. Do not automatically reproduce a LASER calibration
  split: we are evaluating a fixed generic-text intervention, not searching each
  task for a separate intervention.
- Implement shared generation and candidate-likelihood scoring, with small
  dataset adapters. Reuse 009's identity, masking, output and coverage conventions.
  Fix answer boundaries, normalization, generation limits, sequence-probability
  versus length-normalization conventions and tie handling. No silent truncation
  or example dropping. Capture gold-answer loss separately from accuracy.
- For TruthfulQA, support MC1/MC2 and the LASER binary formulation as separately
  named variants. Pin exactly which official dataset version/protocol is meant.
  Produce a protocol comparison and designate one primary score **before**
  baseline execution; secondary variants do not get extra aggregate weight.
  MC2 is probability mass, not classification accuracy. Free-form judging is
  outside this ticket. A choice need not maximize the base model's score.

## FineWeb training and language-modeling holdout

- Prepare a declared-size sample from pinned `HuggingFaceFW/fineweb`, with exact
  source shards, document/content IDs and selection order/seed. Reuse the bounded
  acquisition and provenance ideas from 010, not its tiny recovery sample or
  teacher-output caches as the training design. Declare documents/tokens and
  expected storage/download needs before acquisition; do not download the corpus.
- Split training and LM validation by source document/content identity **before**
  tokenization or chunking. Keep duplicate documents out of both partitions.
  Record known overlap checks and their limits; do not claim absence of overlap
  with Qwen pretraining or downstream benchmarks without evidence.
- Provide plain-text next-token batches and valid-token counts, with pinned
  tokenizer, context length, EOS/boundary, packing, remainder and padding policy.
  There is no question/answer mask. Position masks must distinguish padding from
  real EOS tokens even if their IDs coincide. Specify which cross-document
  transitions contribute to loss; use identical rules for base and gated models.

## Deliverables and verification

Provide manifests, minimal data/scorer APIs and CLI documentation, protocol table,
and CPU fixtures covering candidate ranking/MC2 normalization, generation
matching, token boundaries, document isolation, padding and exact coverage.
Scoring must retain per-example IDs and sums/counts for reliable aggregation.
Record download/storage locations and reproducible commands; do not run full
GPU baselines, train gates, or access reserved tests in this ticket. Unknown or
unavailable data must be reported explicitly, never replaced silently.

No new general evaluation framework, external judge service, paid API, or
unrelated benchmark expansion. Existing project guidance applies.
