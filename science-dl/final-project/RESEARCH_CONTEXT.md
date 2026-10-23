# Research context: Differentiable spectral gates for LASER

**Historical discussion note:** This document originated as a record of a single
discussion with another agent on October 22, 2026 (10/22/26). It was subsequently
revised that day following the owner's meeting with a LASER author and discussion
of comparing gates learned across task settings. Plans and decisions may have
changed since these discussions; consult subsequent project decisions and the
owner's latest instructions for the current direction.

**Status:** Context and ideas for research agents; not an approved proposal or experimental plan. No new experimental results are reported here.  
**Working question:** Do different tasks benefit from suppressing shared spectral components, or do they favor distinct and potentially conflicting spectral interventions?

## Agreed scope and motivation

The selected direction is a **post-training, frozen-model study using differentiable spectral gates**, comparing gates learned separately on different types of data and tasks. This handoff preserves ideas for developing a proposal; it does not fix an execution sequence, require a baseline suite, or authorize experiments.

LASER reports that selectively reducing the rank of pretrained weight matrices can improve performance across multiple task settings. Its intervention retains leading singular components and removes a tail of smaller-singular-value components. This is a selective empirical finding, not a claim that truncation always helps. [LASER, Sharma et al., 2023 preprint / ICLR 2024](https://arxiv.org/abs/2312.13558)

The motivating question is whether separately learned gates reveal shared improvements, task-specific benefits, or interference between tasks. Candidate settings include mathematical problem solving, factual QA, entailment or reading comprehension, and general language modeling. The intended scientific contribution is understanding how spectral utility varies across task settings, supported by both gate comparisons and their effects on held-out performance.

**Considered but intentionally outside current scope:** imposing a spectral regularizer while training or fine-tuning the underlying model, potentially encouraging a spectrum that reduces interference. That would change how representations are learned. The selected project instead intervenes on a fixed pretrained checkpoint. Optional penalties used to fit gates are a separate design choice; they do not reopen backbone training.

## Hypotheses, not conclusions

- Different task settings may favor shared or distinct spectral components.
- Gates fitted on one task may improve performance on other tasks, specialize to their fitting task, or harm performance elsewhere.
- Different gate patterns may produce similar behavior; similar patterns may have different effects across tasks.
- Alternatives include generic pruning/regularization benefits, weight-scale effects, prompt adaptation, optimization artifacts, or data-domain differences.
- Differentiable gates may provide a useful alternative to discrete rank search, but neither superior performance nor lower adaptation cost is established.
- A learned effect may survive binary selection or prefix truncation; it may instead depend on continuous attenuation.

Different masks alone do not establish different knowledge stores. The strongest interpretation available would concern the functional effects of interventions in a particular checkpoint and setting.

## Core intervention and methodological options

For a selected weight matrix, compute its SVD once:

$$
W=U\operatorname{diag}(s)V^\top,\qquad s_1\ge\cdots\ge s_r\ge0.
$$

Keep the original singular vectors and values fixed and learn gates:

$$
\widetilde W(g)=U\operatorname{diag}(s\odot g)V^\top,\qquad g_i\in[0,1].
$$

Only gate parameters change; the backbone, including unselected matrices and other parameters, remains frozen. This changes effective forward-pass weights and involves gate training and data. It is not a training-free extension of LASER. No differentiation through SVD is needed.

Two gate families answer related but distinct questions:

| Option | Interpretation |
| --- | --- |
| Smooth prefix/cutoff gate | A differentiable relaxation of retaining the first `k` components in the original singular-value ordering; closest to LASER rank search. |
| Individual component gates | Independent attenuation, allowing noncontiguous selection; tests whether particular directions matter beyond a tail cutoff. |

Tied spectral bands are another option, especially around nearly equal singular values. Selecting one versus several matrices, MLP versus attention projections, gate initialization, constraints, and any rank or binarization penalties remain undecided. Amplification, sign changes, and learning the singular basis would broaden the intervention beyond the current attenuation framing.

### Task settings, fitting objectives, and transfer

The proposed comparison fits a separate set of gates for each of N task or data settings on the same frozen checkpoint. The number and selection of settings remain open. Candidate settings include:

- **Math:** mathematical problem solving, with the supervised output and scoring protocol still to be chosen.
- **Factual QA:** answer prediction conditioned on a question or prompt.
- **Entailment or reading comprehension:** drawing conclusions from supplied text.
- **General LM:** ordinary next-token prediction on prose as a reference condition.

For supervised task settings, an initial fitting objective could be cross-entropy on target output tokens, excluding prompt tokens. General LM would use ordinary next-token cross-entropy. Whether math supervision includes intermediate solution steps or only final answers remains undecided. Lower fitting loss alone is not evidence of improved held-out task performance.

The central behavioral comparison would be a transfer matrix: evaluate every learned gate set on every held-out task, alongside the untouched model. Rows identify the setting used to fit gates; columns identify the evaluation task. This could distinguish shared improvements, specialization, and interference. Gate overlap, spectral location, and stability across fitting runs would complement these behavioral comparisons; gate differences alone do not establish functional specialization.

For an initial comparison, keep the checkpoint, selected matrices, gate parameterization, initialization scheme, and fitting budget consistent, and document how budgets are matched. Evaluation should use metrics appropriate to each task; compare changes against each task's own baseline rather than treating raw scores across tasks as interchangeable.

Changing task settings also changes **data distribution, output format, answer length, and potentially the fitting objective**. Differences should initially be interpreted as differences between task settings. Same-data diagnostics, matched prompt formats, or answer-only versus full-sequence losses on identical sequences could probe particular confounds. No single control isolates an abstract capability or removes every confound.

### Matching, hardening, and interventions

These are analysis options to refine into a plan, not mandatory experiments:

- **Rank/count matching:** compare masks with the same number of retained components. Fractional gate mass is only a proxy; nonzero soft gates generally retain full algebraic rank.
- **Perturbation matching:** separately compare at similar weight-change magnitude. In the fixed orthonormal basis, `||W̃ − W||²_F = Σᵢ sᵢ²(1 − gᵢ)²`. Equal retained count does not imply equal perturbation or retained energy; matching both may be difficult.
- **Hardening:** distinguish thresholded binary masks, fixed-count selection, and contiguous prefix cuts. A binary nonprefix mask is low rank but is not LASER-style truncation. A soft-to-hard performance gap would limit claims about discrete component selection.
- **Removal/restoration:** remove selected components from the original model and restore them into a gated model, holding the remaining intervention fixed. Opposing performance changes across tasks and their reversal could support a functional tradeoff. Restoration in an already modified network measures a conditional effect, not the same effect as standalone removal.
- **Comparators:** untouched weights, LASER-style prefix cuts, scalar attenuation, and matched random selections could help distinguish selection from scale or generic damage. Closest-method reproductions and matched tuning budgets are possibilities, not a required suite. Information access and compute cost are separate fairness questions.
- **Diagnostics:** compare gate patterns, overlap, stability, and local gate gradients. Local gradients need not predict finite deletion effects; interacting components can behave differently together.

## Initial candidates, not commitments

| Area | Candidate starting points and cautions |
| --- | --- |
| Model | An accessible pretrained base model that fits available resources; a smaller checkpoint for feasibility work or an original-paper setting for comparability. GPT-J is a concrete original LASER reference, not a selected checkpoint. No model family, size, revision, or hardware is agreed. [Original LASER experiments](https://arxiv.org/html/2312.13558v1) |
| Math | A mathematical problem-solving source suitable for the checkpoint and available resources. Final-answer versus worked-solution supervision, answer checking, and difficulty remain to be selected. |
| Factual probes | CounterFact, including true factual targets and paraphrases; TriviaQA for natural-language QA; Natural Questions as another possible transfer source. Counterfactual edit targets and document-grounded versus closed-book variants need care. |
| Entailment or reading comprehension | A setting in which answers depend on supplied text. Label scoring, context length, and prompt format remain to be selected. |
| General text | WikiText-2/103 as draft candidates; PILE as an original LASER reference; another prose domain for transfer. Availability, licensing, variants, and preprocessing remain to be resolved. |

No dataset is predetermined. Fitting versus evaluation roles, split sizes, token budgets, and hyperparameters remain open. Grouping related examples and paraphrases, cross-source overlap, answer equivalence, difficulty, and validation/test separation affect what any result would mean.

## Literature and uncertainty

The original handoff identified the following relevant work and reported checking primary-source abstracts/pages, with a targeted look at the thesis. These literature notes are retained from that handoff; this is not an exhaustive cited-by search or full method audit.

| Work | Relevance and limits |
| --- | --- |
| [Spectral Modulation, Sun et al., 2024](https://aclanthology.org/2024.findings-emnlp.224/) | Post-hoc spectral modification aimed at improving predictions. Spectrum modification is established related work; exact overlap needs method-level comparison. |
| [Compress to Impress, Sreeram et al., 2025](https://arxiv.org/abs/2510.20800) | Explicit LASER follow-on using singular-value gradients to identify candidate matrices and extending the factorization search. Gradient-guided selection is already explored. |
| [LLRC, Sundrani et al., LREC 2026](https://aclanthology.org/2026.lrec-1.787/) | Learns singular-value mask weights using intermediate-activation matching while training only masks. Close overlap with the proposed mechanism, though the motivating objective differs. |
| [Sundrani MSc thesis, 2024](https://project-archive.inf.ed.ac.uk/msc/20247298/msc_proj.pdf) | Earlier LLRC antecedent. The thesis and later paper should not be counted as independent discoveries. |
| [SoftLMs, Bhatnagar et al., 2024](https://arxiv.org/abs/2411.10543) | Differentiable soft thresholds for adaptive rank selection. Exact trainable tensors and basis assumptions need checking before equating it with frozen-basis gates. |
| [SVFT, Lingam et al., 2024](https://arxiv.org/abs/2405.19597) | Learns sparse coefficients of singular-vector outer products; related spectral-coordinate adaptation with a broader intervention family. |
| [FermiGrad / PivGa, Rausch et al., 2025 preprint](https://arxiv.org/abs/2512.03062) | Continuous relaxation of singular-value truncation for rank selection; another close methodological neighbor. Full algorithm comparison remains open. |

Do not claim “first differentiable LASER,” assume every neighbor cites LASER, or describe this list as a ranking of its most important extensions. Whether the proposed comparison of gates and transfer across task settings is novel remains unresolved. A plausible contribution is the cross-task comparison plus removal/restoration evidence, contingent on a fuller literature review.

## Risks and interpretation limits

Gate differences may reflect unequal rank, scale, data, optimization, or selection budgets. Task gains may reflect output priors, formatting, or answer length rather than the intended capability. Nearly degenerate singular values permit basis rotations, so individual-coordinate identities can be unstable; indices are not semantic features transferable across models. Pretraining contamination remains uncertain even with disjoint adaptation splits.

Numerical reconstruction, matrix orientation, and accidental backbone updates could invalidate an intervention. Frozen parameters still require backpropagation through activations; SVD and factorized full-rank execution can be expensive. Low rank does not automatically imply faster inference.

Small singular values are not proven noise. A tradeoff between evaluated tasks would not establish universal harm, a clean decomposition into capabilities, or general reasoning improvement. Perplexity captures only part of language competence. Null, mixed, and soft-only findings remain informative.

## Open decisions for proposal development

- What precise claim is worth testing, and what would distinguish competing explanations?
- Which checkpoint, matrices, gate family, and resource budget make that claim tractable?
- Which task settings and data sources, same-data diagnostics, splits, and transfer evaluation protocols are appropriate?
- How should retained count, perturbation, hardening, and tuning/information access be compared?
- Which interventions and literature comparisons add enough evidence to justify their cost?
- What uncertainty analysis, transfer tests, and reporting scope fit the eventual claim?

Agents should use this document to help refine the proposal and later execution plan. Unresolved choices are not defaults, and suggested analyses are not assignments or acceptance gates.

## Provenance

Originally based on the uploaded **“Research context: Differentiable spectral gates for LASER”** and readable user turns in **“Proposal feedback”**, conversation `6ad96c4f-f400-83e8-982a-d4d70403ee58`. Earlier assistant turns were returned as opaque references, so their full contents could not be recovered. The excluded training-time idea was retained from the owner's request at that time; missing details have not been invented.

Revised on October 22, 2026 after the owner reported a meeting with a LASER author, reviewed the breadth of the paper's task results in this chat, and proposed comparing gates fitted on different types of data. This revision updates the research framing and candidate comparisons; no experiments have been run. The previously rendered PDF has not been regenerated and reflects an earlier version.
