# Research context: Differentiable spectral gates for LASER

**Historical discussion note:** This document records a single discussion with
another agent on October 22, 2026 (10/22/26). Plans and decisions may have changed
since that discussion; consult subsequent project decisions and the owner's latest
instructions for the current direction.

**Status:** Context and ideas for research agents; not an approved proposal or experimental plan. No new experimental results are reported here.  
**Working question:** What do the spectral components removed by LASER actually do?

## Agreed scope and motivation

The selected direction is a **post-training, frozen-model study using differentiable spectral gates**, centered on factual recall versus general language modeling. This handoff preserves ideas for developing a proposal; it does not fix an execution sequence, require a baseline suite, or authorize experiments.

LASER reports that selectively reducing the rank of pretrained weight matrices can improve downstream performance, including factual predictions. Its intervention retains leading singular components and removes a tail of smaller-singular-value components. This is a selective empirical finding, not a claim that truncation always helps. [LASER, Sharma et al., 2023 preprint / ICLR 2024](https://arxiv.org/abs/2312.13558)

The motivating question is whether removed components are broadly unhelpful, or whether some support ordinary language modeling while interfering with factual predictions. The intended scientific contribution is understanding objective-dependent spectral utility, rather than merely implementing a differentiable mask.

**Considered but intentionally outside current scope:** imposing a spectral regularizer while training or fine-tuning the underlying model, potentially encouraging a spectrum that reduces interference. That would change how representations are learned. The selected project instead intervenes on a fixed pretrained checkpoint. Optional penalties used to fit gates are a separate design choice; they do not reopen backbone training.

## Hypotheses, not conclusions

- Factual QA and general next-token prediction may favor different spectral components.
- Some components whose suppression improves QA may be useful for LM; removing them could improve factual predictions while increasing LM loss.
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

### Objectives and the same-data confound

The central comparison is between separately learned gates under:

- **Factual QA:** cross-entropy on true answer tokens conditioned on a question/prompt, with prompt tokens excluded from the answer-only loss.
- **General LM:** ordinary next-token cross-entropy on text.

Both gate sets can be evaluated on both factual QA and held-out LM loss/perplexity, alongside paraphrase robustness and spectral patterns. QA training loss alone is not evidence of improved factual recall.

QA versus general text changes **both objective and data distribution**. A same-data diagnostic could compare answer-only and full-sequence losses on identical QA sequences. Related expository text or prompt-format controls could probe domain and formatting effects. Full-sequence QA loss is not equivalent to general-text LM, and no single control removes every confound.

### Matching, hardening, and interventions

These are analysis options to refine into a plan, not mandatory experiments:

- **Rank/count matching:** compare masks with the same number of retained components. Fractional gate mass is only a proxy; nonzero soft gates generally retain full algebraic rank.
- **Perturbation matching:** separately compare at similar weight-change magnitude. In the fixed orthonormal basis, `||W̃ − W||²_F = Σᵢ sᵢ²(1 − gᵢ)²`. Equal retained count does not imply equal perturbation or retained energy; matching both may be difficult.
- **Hardening:** distinguish thresholded binary masks, fixed-count selection, and contiguous prefix cuts. A binary nonprefix mask is low rank but is not LASER-style truncation. A soft-to-hard performance gap would limit claims about discrete component selection.
- **Removal/restoration:** remove selected components from the original model and restore them into a gated model, holding the remaining intervention fixed. Opposing QA/LM changes and their reversal could support a functional tradeoff. Restoration in an already modified network measures a conditional effect, not the same effect as standalone removal.
- **Comparators:** untouched weights, LASER-style prefix cuts, scalar attenuation, and matched random selections could help distinguish selection from scale or generic damage. Closest-method reproductions and matched tuning budgets are possibilities, not a required suite. Information access and compute cost are separate fairness questions.
- **Diagnostics:** compare gate patterns, overlap, stability, and local gate gradients. Local gradients need not predict finite deletion effects; interacting components can behave differently together.

## Initial candidates, not commitments

| Area | Candidate starting points and cautions |
| --- | --- |
| Model | An accessible pretrained base model that fits available resources; a smaller checkpoint for feasibility work or an original-paper setting for comparability. GPT-J is a concrete original LASER reference, not a selected checkpoint. No model family, size, revision, or hardware is agreed. [Original LASER experiments](https://arxiv.org/html/2312.13558v1) |
| Factual probes | CounterFact, including true factual targets and paraphrases; TriviaQA for natural-language QA; Natural Questions as another possible transfer source. Counterfactual edit targets and document-grounded versus closed-book variants need care. |
| General text | WikiText-2/103 as draft candidates; PILE as an original LASER reference; another prose domain for transfer. Availability, licensing, variants, and preprocessing remain to be resolved. |

No dataset is predetermined. Fitting versus evaluation roles, split sizes, token budgets, and hyperparameters remain open. Fact/paraphrase grouping, cross-source overlap, answer aliases, and validation/test separation affect what any result would mean.

## Literature and uncertainty

The original draft identified the following relevant work. Primary-source abstracts/pages were checked for this revision, with a targeted look at the thesis; this is not an exhaustive cited-by search or full method audit.

| Work | Relevance and limits |
| --- | --- |
| [Spectral Modulation, Sun et al., 2024](https://aclanthology.org/2024.findings-emnlp.224/) | Post-hoc spectral modification aimed at improving predictions. Spectrum modification is established related work; exact overlap needs method-level comparison. |
| [Compress to Impress, Sreeram et al., 2025](https://arxiv.org/abs/2510.20800) | Explicit LASER follow-on using singular-value gradients to identify candidate matrices and extending the factorization search. Gradient-guided selection is already explored. |
| [LLRC, Sundrani et al., LREC 2026](https://aclanthology.org/2026.lrec-1.787/) | Learns singular-value mask weights using intermediate-activation matching while training only masks. Close overlap with the proposed mechanism, though the motivating objective differs. |
| [Sundrani MSc thesis, 2024](https://project-archive.inf.ed.ac.uk/msc/20247298/msc_proj.pdf) | Earlier LLRC antecedent. The thesis and later paper should not be counted as independent discoveries. |
| [SoftLMs, Bhatnagar et al., 2024](https://arxiv.org/abs/2411.10543) | Differentiable soft thresholds for adaptive rank selection. Exact trainable tensors and basis assumptions need checking before equating it with frozen-basis gates. |
| [SVFT, Lingam et al., 2024](https://arxiv.org/abs/2405.19597) | Learns sparse coefficients of singular-vector outer products; related spectral-coordinate adaptation with a broader intervention family. |
| [FermiGrad / PivGa, Rausch et al., 2025 preprint](https://arxiv.org/abs/2512.03062) | Continuous relaxation of singular-value truncation for rank selection; another close methodological neighbor. Full algorithm comparison remains open. |

Do not claim “first differentiable LASER,” assume every neighbor cites LASER, or describe this list as a ranking of its most important extensions. Whether the exact paired QA-versus-LM intervention study is novel remains unresolved. A plausible contribution is the objective comparison plus removal/restoration evidence, contingent on a fuller literature review.

## Risks and interpretation limits

Gate differences may reflect unequal rank, scale, data, optimization, or selection budgets. QA gains may reflect answer priors or formatting rather than recall. Nearly degenerate singular values permit basis rotations, so individual-coordinate identities can be unstable; indices are not semantic features transferable across models. Pretraining contamination remains uncertain even with disjoint adaptation splits.

Numerical reconstruction, matrix orientation, and accidental backbone updates could invalidate an intervention. Frozen parameters still require backpropagation through activations; SVD and factorized full-rank execution can be expensive. Low rank does not automatically imply faster inference.

Small singular values are not proven noise. A QA–LM tradeoff would not establish universal harm, a syntax-versus-facts decomposition, or general reasoning improvement. Perplexity captures only part of language competence. Null, mixed, and soft-only findings remain informative.

## Open decisions for proposal development

- What precise claim is worth testing, and what would distinguish competing explanations?
- Which checkpoint, matrices, gate family, and resource budget make that claim tractable?
- Which QA/text sources, same-data diagnostics, splits, and evaluation protocols are appropriate?
- How should retained count, perturbation, hardening, and tuning/information access be compared?
- Which interventions and literature comparisons add enough evidence to justify their cost?
- What uncertainty analysis, transfer tests, and reporting scope fit the eventual claim?

Agents should use this document to help refine the proposal and later execution plan. Unresolved choices are not defaults, and suggested analyses are not assignments or acceptance gates.

## Provenance

Based on the uploaded **“Research context: Differentiable spectral gates for LASER”** and readable user turns in **“Proposal feedback”**, conversation `6ad96c4f-f400-83e8-982a-d4d70403ee58`. Earlier assistant turns were returned as opaque references, so their full contents could not be recovered. The excluded training-time idea is retained from the user's present request; missing details have not been invented. No repository was modified and no experiments were run for this handoff.
