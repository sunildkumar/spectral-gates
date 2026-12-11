# Science of Deep Learning final deliverables

Planning note for the spectral-gating project. Updated December 10, 2026.

## Course requirements

- **Presentation:** Plan for **6 minutes of prepared remarks and 4 minutes of Q&A**. This is the current expected format.
- **Written report and code repository:** The professor requires both for every project format. Write the report as a blog post using the ICLR 2026 Blog Track as a style and presentation reference. Course deadlines, submission location, any word limit, and repository access instructions are still to be confirmed.
- **Final project:** The supplied rubric lists reports and presentations at **25% of the course grade** and gives three criteria without separate weights.
- **Midterm:** The supplied guidance assigns **10% of the course grade** and says the assessment is similar. It asks for a clear project direction and initial experiments that motivate it.

| Criterion | What to show in this project |
|---|---|
| Quality of the question | Explain why it matters whether a frozen language model needs task-specific spectral attenuation. Ask how much specialist performance one jointly trained gate can retain. |
| Quality of the experiments | Explain the frozen basis, learned parameters, comparison conditions, validation selection, held-out assessment, and paired uncertainty. Interpret both gains and regressions. |
| Clarity | Introduce spectral gating with a simple schematic, then give readers one clear figure for the main result. Put full tables and reproduction details within reach. |

The 2026 track guide illustrates a short abstract, linked contents, figures,
and citations. Its call emphasizes pedagogical clarity, novel perspectives,
empirical extensions, and informative negative findings. Use these as
editorial cues for the course submission.

[Professor's ICLR event reference](https://iclr.cc/virtual/2026/events/BlogTrack-2026) ·
[2026 call](https://iclr-blogposts.github.io/2026/call/) ·
[2026 formatting and submission guide](https://iclr-blogposts.github.io/2026/submitting/)

## Midterm feedback and final-report implications

[Original TA feedback, November 17, 2026](feedback/Midterm_Feedback_06_Sunil_Kumar.docx)

- **Position the contribution.** Describe independent gates as an attenuation-only specialization of singular value fine-tuning (SVF) as formulated in the Transformer² paper. Both freeze the singular vectors and learn a multiplier per component. The paper defines real-valued multipliers, while our main experiments use [0, 1]. Use this comparison specifically for the paper's formulation. The released default training policy also uses [0, 1], so the range alone cannot support a novelty claim. [Transformer², §3.2](https://arxiv.org/html/2501.06252v2#S3.SS2) · [Released policy](https://github.com/SakanaAI/self-adaptive-llms/blob/main/policy/base.py#L48-L49) · [Default configuration](https://github.com/SakanaAI/self-adaptive-llms/blob/main/cfgs/policy/default.yaml#L1-L9)
  - **Use LASER to motivate the experiment.** LASER keeps the largest singular values and zeros the rest in a selected matrix. Our smooth cutoff and independent gates both act within [0, 1], so the comparison asks how much flexibility helps within attenuation-only methods. Lead with the learned interleaving of retained and suppressed components. Treat the wider-range pilot as a follow-up ablation. [LASER, §4](https://openreview.net/pdf?id=ozX92bu8VA#page=4)
  - **State what the comparison establishes.** Independent gates also have more trainable parameters than the smooth cutoff. Their gains demonstrate the benefit of the more flexible gate family in this setup. Isolating the effect of breaking rank order requires a separate control. Keep any unmeasured alignment with LASER's drop choices open.
- **Critique 1 · CounterFact split.** In Methods, explain that prompt variants of a single fact share a fact ID, that split assignments use that ID, and that calibration excludes facts crossing into the locked assessment boundary. Before drafting claims about leakage, check the executed split manifests for pairwise fact overlap and audit subject overlap across distinct facts using the dataset's subject identifier when available. Report overlap and prior assessment use. Describe fact-level and subject-level separation separately, and flag affected results if an overlap is found. The published split and raw results remain traceable. [Historical split builder](gate_data.py) · [Supervised calibration](supervised_tasks.py)
- **Critique 2 · Breadth and single-seed evidence.** We prioritized covering eight tasks and three Qwen3 sizes (0.6B, 1.7B, and 4B) within the project compute budget. Put the full task-by-size comparison in the report or appendix, including ties and regressions, and report the count of gains against each named baseline. Use this breadth to show that the observed pattern recurs across tasks and sizes within one model family. The headline joint-gate result covers 0.6B and 1.7B only. State that the runs use one training seed per configuration. Paired assessment intervals quantify variation over evaluation examples and leave training-seed variability unmeasured. [Scaling tables](https://github.com/sunildkumar/nyu/pull/106) · [Joint-gate results](https://github.com/sunildkumar/nyu/pull/139)
- **Critique 4 · Methods and table cleanup.** Check each reported configuration against its executed run record. State the initial gate value or initialization rule, the cutoff sigmoid temperature where applicable, and the L1 penalty weight, including zero where verified. Give every table a unique number or caption anchor and check all references in the rendered report.

### Critique 3 · What the comparisons establish

| Question raised by the feedback | Evidence needed to answer it |
|---|---|
| Do the gates compete with LoRA at the same trainable parameter budget? | Report the actual counts. A separately specified parameter-matched LoRA control, such as rank-1 on a declared subset of matrices, would address the budget question while introducing a placement difference to disclose. The FEVER experiment compares fitting or search compute across independent gates, composed LASER, and rank-1 and rank-8 LoRA. [FEVER compute ticket](https://github.com/sunildkumar/nyu/pull/142) |
| Are the gates mainly rediscovering the tail that LASER would remove? | Measure gate values or attenuation against singular-value rank within each matrix. Measure overlap with the relevant LASER drop mask on matrices where both are defined. Summarize by task and layer, and keep the observed interleaving separate from measured rank alignment. |
| Does weaker transfer reflect general language-model forgetting? | Compare the same task-trained checkpoints against their frozen base on a common held-out FineWeb token set, using token-weighted next-token cross-entropy. The prior FineWeb-trained result answers a different question. Off-task score drops alone support a transfer finding. |


## Story to tell

**Working title:** Can One Spectral Gate Replace Eight Task-Specific Gates?

1. **Motivate the question.** Use the earlier LASER-style calibration or cutoff-versus-independent comparison as a short motivating experiment. Introduce the frozen SVD basis and explain how a trainable multiplier attenuates one component.
2. **Lead with the joint gate.** One jointly trained gate came within **0.88 percentage points** of the eight specialist gates at Qwen3-0.6B Base and **1.32 points** at 1.7B. Plot joint minus specialist for each task, with paired assessment-group intervals and a zero line. Call out 1.7B HotpotQA. Explain that the mean gives each native task score equal weight, including question-macro normalized T/F probability for TruthfulQA.
3. **Show what transfers without target-task training.** At 0.6B, the held-out median, sparse consensus, and any-donor mask averaged **+1.99**, **+2.78**, and **−0.34** points over dense base, respectively. Show a gain and a regression alongside the shuffled controls. The joint gate used target-task fitting examples. The held-out masks used the other seven tasks' checkpoints.
4. **Include a negative result.** In the single-seed CounterFact pilot, [0, 1] led at **38.50%**, followed by reversal at **31.20%** and amplification at **29.65%**. Use the clipping test to explain how those two checkpoints used out-of-range values.
5. **Scope the inference.** One seed per size, unequal training exposure between joint and specialist fits, shared donors across held-out folds, and prior assessment monitoring. Frame the conclusions around measured task performance. Claims about semantic localization, inference speed, or generalizing the range result require separate evidence.

[Research context](RESEARCH_CONTEXT.md) ·
[Joint fits and paired results](https://github.com/sunildkumar/nyu/pull/139) ·
[Held-out median and paired results](https://github.com/sunildkumar/nyu/pull/135) ·
[Union and sparse consensus results](https://github.com/sunildkumar/nyu/pull/138) ·
[Median and wider-range tables](https://github.com/sunildkumar/nyu/pull/136)

## Six-minute presentation

| Time | What the audience should take away |
|---|---|
| 0:00–0:45 | The question and why one shared gate might be useful. |
| 0:45–1:35 | How a spectral gate works. Show the frozen factors and trainable multipliers. |
| 1:35–2:25 | How the base, joint gate, specialists, and held-out controls differ. |
| 2:25–4:10 | The joint-versus-specialist figure, both model sizes, and the HotpotQA exception. |
| 4:10–5:20 | What transferred from other tasks, with one gain and one regression. |
| 5:20–6:00 | The supported conclusion and its scope. |

For the four-minute Q&A, keep the full per-task table, parameter counts and
training exposure, held-out controls, and wider-range clipping ablation on
backup slides. Prepare concise answers about novelty relative to LASER and
related spectral adaptation, fairness of the joint/specialist comparison,
what the shuffles control for, how checkpoints were selected, and what the
paired intervals measure.

## Blog post and code repository

Aim for **2,600–3,500 body words** and **four to five main exhibits**.
This is a drafting target based on the archive and our scope.

| Section | First-pass words | Exhibit or evidence |
|---|---:|---|
| Question and takeaway | 250 | Two- or three-sentence standfirst and motivating result |
| How a spectral gate works and how it was tested | 450 | Gate schematic and compact comparison of training data access |
| One joint gate gets close to specialists | 750 | Main figure with eight task deltas per size and paired intervals |
| How much transfers without target-task training? | 600 | Held-out transfer figure showing gains and regressions |
| What happens when gates can amplify or reverse? | 300 | Compact pilot and clipping table |
| What the experiments establish | 350 | Limitations, takeaway, links to appendix and code |
| **First-pass total** | **2,700** | |

Use result-oriented headings and captions that identify the comparison, units,
and controls. Link full methods and paired evidence from the relevant section.
Reuse the main figure in both deliverables so its comparisons and axes match.

For the code submission, provide one project entry point with the exact
revision, environment setup, a small CPU verification command, and the commands
to regenerate the figures from verified results. Link each headline result to
its configuration and evidence. Explain which artifacts are bundled, which
require separate access, and what a grader can reproduce without GPUs. Check
grader access before submission.

Draft the joint-versus-specialist figure and caption first, then use them
to anchor the talk and the post.

## Blog post template

ICLR provides a Markdown starter and a rendered sample. The starter uses
the Distill layout and YAML front matter for the title, a short abstract,
authors, linked contents, and a BibTeX bibliography. The rendered sample
shows how to lay out equations, static figures, captions, citations,
and tables. For the course, start with the plain Markdown outline below.
If the class calls for the rendered Distill layout, use the official starter
and keep the contents entries synchronized with the headings. Treat the
conference's publication workflow separately from the course instructions.

[Official 2026 Markdown starter](https://github.com/iclr-blogposts/2026/blob/main/_posts/2026-04-27-distill-example.md) ·
[Rendered sample](https://iclr-blogposts.github.io/2026/blog/2026/distill-example/) ·
[Formatting guide](https://iclr-blogposts.github.io/2026/submitting/)

```markdown
# Can One Spectral Gate Replace Eight Task-Specific Gates?

[Two or three sentences on the question, the result, and its scope.]

## Why share a spectral gate?
## How spectral gating works
## One joint gate comes close to eight specialists
## What transfers without target-task training?
## Do wider gate ranges help?
## What the experiments establish
## Code and reproducibility
```

## 2025 ICLR blog archive analysis

Fetched all **47 individual articles** linked in the index's main post list.
The corpus includes the **46 posts dated 2025**. The other listing, about
private evaluators, was dated November 22, 2024. Posts listed only in the
separate archive, including sample templates, were outside the sampling frame.
All 46 included pages had an article body and populated contents.
Collection date was December 10, 2026.
[2025 post index](https://iclr-blogposts.github.io/2025/blog/index.html)

| Measure | Median | Middle 50% | Range |
|---|---:|---:|---:|
| Approximate body words | 3,532 | 2,623–4,302 | 1,327–9,384 |
| Published reading estimate (min) | 25.5 | 21–34.25 | 9–82 |
| Top-level contents entries | 5.5 | 5–7.75 | 2–13 |
| Embedded media elements | 7 | 4–10.75 | 0–56 |
| HTML tables | 1 | 0–2 | 0–8 |

- **Structure.** All 46 posts provided contents. **31/46** explicitly labeled an introduction, background, or motivation. **35/46** used a conclusion, takeaways, summary, or similar closing label. Six used an explicit limitations or caveats heading. This measures heading labels only.
- **Evidence.** **43/46** included media, **26/46** contained HTML tables, and **14/46** had preformatted blocks. **15/46** linked directly to GitHub in the body. Multiple media elements can form one figure.
- **Length.** The corpus mixes empirical reports, tutorials, and commentary. Published reading estimates and body word counts differ in what they capture. *Flow With What You Know*, for example, has an 82-minute label and about 3,545 counted words. Word count is the more useful drafting budget here. [Example](https://iclr-blogposts.github.io/2025/blog/flow-with-what-you-know/)

### Three relevant writing models

| Example | Measured length | What to borrow |
|---|---:|---|
| [Pre-training of Foundation Adapters for LLM Fine-tuning](https://iclr-blogposts.github.io/2025/blog/foundation-adapter/) | ~1,327 words, 4 top-level entries | Compact adaptation setup followed by experiment subsections organized around what each comparison shows. |
| [Multi-LLM-Agents Debate](https://iclr-blogposts.github.io/2025/blog/mad/) | ~2,666 words, 5 top-level entries | Clear formulation, evaluation setup, results, and discussion. The simple baseline makes mixed outcomes interpretable. |
| [Does Editing Provide Evidence for Localization?](https://iclr-blogposts.github.io/2025/blog/localization/) | ~3,612 words, 9 top-level entries | Findings in headings, randomized controls that shape the interpretation, and detailed procedures after the discussion. |

### Measurement method

Parsed HTML with Beautiful Soup 4.15.0. Extracted post-title links from the
index's main post list and read the displayed date and reading estimate from
each card. Used the first article body, excluding the separate bibliography
container. Removed contents navigation, nested appendix containers, citation
and footnote tags, scripts, templates, code, tables, and common TeX-delimited
math for word counts. Counted Unicode word-like tokens with hyphenated terms
treated as single tokens. Headings, captions, and any appendix prose inside
the main body without separate markup remain in the count. Some rendered
math or other non-prose tokens may remain.

Counted top-level entries from the linked top-level contents rows. Searched
H1–H4 headings for the labels above. Counted image, video, iframe, and SVG
elements as media. Reading estimates came from the site. Quartiles use
inclusive linear interpolation.

<details>
<summary>Per-post measurements (46 articles)</summary>

| Post | Body words | Site minutes | Top-level entries | Media | Tables |
|---|---:|---:|---:|---:|---:|
| [A primer on analytical learning dynamics of nonlinear neural networks](https://iclr-blogposts.github.io/2025/blog/analytical-simulated-dynamics/) | 3,689 | 32 | 5 | 3 | 0 |
| [A Visual Dive into Conditional Flow Matching](https://iclr-blogposts.github.io/2025/blog/conditional-flow-matching/) | 3,519 | 44 | 4 | 28 | 1 |
| [An Illustrated Guide to Automatic Sparse Differentiation](https://iclr-blogposts.github.io/2025/blog/sparse-autodiff/) | 5,352 | 46 | 8 | 27 | 0 |
| [Analysing The Spectral Biases in Generative Models](https://iclr-blogposts.github.io/2025/blog/analysing-the-spectral-biases-in-generative-models/) | 3,967 | 30 | 5 | 8 | 0 |
| [Avoid Overclaims - Summary of Complexity Bounds for Algorithms in Minimization and Minimax Optimization](https://iclr-blogposts.github.io/2025/blog/opt-summary/) | 4,377 | 36 | 6 | 3 | 6 |
| [Building Blocks of Differentially Private Training](https://iclr-blogposts.github.io/2025/blog/building-blocks-of-differentially-private-training/) | 5,209 | 43 | 5 | 16 | 0 |
| [Can LLM Simulations Truly Reflect Humanity? A Deep Dive](https://iclr-blogposts.github.io/2025/blog/rethinking-llm-simulation/) | 3,227 | 21 | 8 | 7 | 1 |
| [Cross-Layer Orthogonal Vectors Pruning and Fine-Tuning](https://iclr-blogposts.github.io/2025/blog/pessa/) | 3,805 | 35 | 6 | 6 | 2 |
| [Do not write that jailbreak paper](https://iclr-blogposts.github.io/2025/blog/do-not-write-jailbreak-papers/) | 1,907 | 12 | 4 | 0 | 1 |
| [Do vision models perceive objects like toddlers ?](https://iclr-blogposts.github.io/2025/blog/toddlers-vs-vismodels/) | 4,733 | 30 | 5 | 10 | 0 |
| [Does Editing Provide Evidence for Localization?](https://iclr-blogposts.github.io/2025/blog/localization/) | 3,612 | 26 | 9 | 9 | 0 |
| [Factual Context Validation and Simplification: A Scalable Method to Enhance GPT Trustworthiness and Efficiency](https://iclr-blogposts.github.io/2025/blog/factual-validation-simplification/) | 3,879 | 31 | 12 | 6 | 4 |
| [Fine-Tuning Token-Based Large Multimodal Models: What Works, What Doesn’t and What's Next](https://iclr-blogposts.github.io/2025/blog/fine-tuning-token-based-large-multimodal-models/) | 4,574 | 32 | 7 | 13 | 1 |
| [Flaws of ImageNet, Computer Vision's Favorite Dataset](https://iclr-blogposts.github.io/2025/blog/imagenet-flaws/) | 7,430 | 57 | 11 | 56 | 8 |
| [Flow With What You Know](https://iclr-blogposts.github.io/2025/blog/flow-with-what-you-know/) | 3,545 | 82 | 5 | 17 | 0 |
| [How do we interpret the outputs of a neural network trained on classification?](https://iclr-blogposts.github.io/2025/blog/interpret-classification/) | 3,497 | 21 | 6 | 7 | 0 |
| [How to visualize training dynamics in neural networks](https://iclr-blogposts.github.io/2025/blog/visualizing-training/) | 1,618 | 11 | 5 | 8 | 0 |
| [In Search of the Engram in LLMs: A Neuroscience Perspective on the Memory Functions in AI Models](https://iclr-blogposts.github.io/2025/blog/engram/) | 2,807 | 18 | 4 | 4 | 0 |
| [Intricacies of Feature Geometry in Large Language Models](https://iclr-blogposts.github.io/2025/blog/feature-geometry/) | 3,059 | 25 | 8 | 8 | 2 |
| [Linear Recurrences Accessible to Everyone](https://iclr-blogposts.github.io/2025/blog/linrec/) | 3,594 | 59 | 4 | 4 | 2 |
| [LLMs' Potential Influences on Our Democracy: Challenges and Opportunities](https://iclr-blogposts.github.io/2025/blog/llm-democracy/) | 2,056 | 12 | 2 | 0 | 0 |
| [Lost in Prediction: Why Social Media Narratives Don't Help Macroeconomic Forecasting?](https://iclr-blogposts.github.io/2025/blog/lost-in-prediction/) | 3,774 | 26 | 5 | 7 | 3 |
| [Mechanistic Interpretability Meets Vision Language Models: Insights and Limitations](https://iclr-blogposts.github.io/2025/blog/vlm-understanding/) | 4,570 | 29 | 4 | 0 | 0 |
| [Models trained with unnormalized density functions: A need for a course correction](https://iclr-blogposts.github.io/2025/blog/ebm-vs-mcmc/) | 4,705 | 41 | 12 | 37 | 4 |
| [Multi-LLM-Agents Debate - Performance, Efficiency, and Scaling Challenges](https://iclr-blogposts.github.io/2025/blog/mad/) | 2,666 | 20 | 5 | 4 | 3 |
| [Multi-modal Learning: A Look Back and the Road Ahead](https://iclr-blogposts.github.io/2025/blog/multimodal-learning/) | 2,121 | 17 | 4 | 6 | 1 |
| [On LLM Knowledge Distillation - A Comparison between Forward KL and Reverse KL](https://iclr-blogposts.github.io/2025/blog/llm-knowledge-distil/) | 1,915 | 24 | 5 | 11 | 1 |
| [On the Computation of the Fisher Information in Continual Learning](https://iclr-blogposts.github.io/2025/blog/fisher/) | 2,609 | 18 | 6 | 2 | 2 |
| [Open-Source vs Close-Source: The Context Utilization Challenge](https://iclr-blogposts.github.io/2025/blog/llm-context-utilization/) | 3,128 | 21 | 10 | 7 | 1 |
| [Pitfalls of Evidence-Based AI Policy](https://iclr-blogposts.github.io/2025/blog/pitfalls-of-evidence-based-ai-policy/) | 5,602 | 37 | 7 | 4 | 1 |
| [Positional Embeddings in Transformer Models: Evolution from Text to Vision Domains](https://iclr-blogposts.github.io/2025/blog/positional-embedding/) | 4,319 | 32 | 13 | 7 | 3 |
| [Pre-training of Foundation Adapters for LLM Fine-tuning](https://iclr-blogposts.github.io/2025/blog/foundation-adapter/) | 1,327 | 9 | 4 | 4 | 0 |
| [Reassessing EMNLP 2024’s Best Paper: Does Divergence-Based Calibration for Membership Inference Attacks Hold Up?](https://iclr-blogposts.github.io/2025/blog/calibrated-mia/) | 1,518 | 11 | 9 | 3 | 2 |
| [Reexamining the Aleatoric and Epistemic Uncertainty Dichotomy](https://iclr-blogposts.github.io/2025/blog/reexamining-the-aleatoric-and-epistemic-uncertainty-dichotomy/) | 3,204 | 23 | 4 | 4 | 1 |
| [Repurposing in AI: A Distinct Approach or an Extension of Creative Problem Solving?](https://iclr-blogposts.github.io/2025/blog/repurposing/) | 3,432 | 23 | 6 | 5 | 0 |
| [Restating the Proof of Linear Convergence for Linear GNNs](https://iclr-blogposts.github.io/2025/blog/linear-gnn-convergence-restated/) | 2,272 | 24 | 6 | 8 | 0 |
| [Rethinking Graph Prompts: Unraveling the Power of Data Manipulation in Graph Neural Networks](https://iclr-blogposts.github.io/2025/blog/rethinking-graph-prompts/) | 3,616 | 31 | 11 | 3 | 0 |
| [SPD Attack - Prevention of AI Powered Image Editing by Image Immunization](https://iclr-blogposts.github.io/2025/blog/spd/) | 2,354 | 23 | 7 | 10 | 2 |
| [Steering LLMs' Behavior with Concept Activation Vectors](https://iclr-blogposts.github.io/2025/blog/steering-llms-behavior/) | 3,244 | 21 | 5 | 11 | 0 |
| [The Illustrated AlphaFold](https://iclr-blogposts.github.io/2025/blog/the-illustrated-alphafold/) | 9,384 | 73 | 6 | 53 | 1 |
| [The Lottery LLM Hypothesis, Rethinking What Abilities Should LLM Compression Preserve?](https://iclr-blogposts.github.io/2025/blog/the-lottery-llm-hyperthesis/) | 3,569 | 24 | 7 | 5 | 3 |
| [Towards more rigorous evaluations of language models](https://iclr-blogposts.github.io/2025/blog/towards-more-rigorous-llm-evals/) | 6,011 | 52 | 5 | 14 | 5 |
| [Understanding Methods for Scalable MCTS](https://iclr-blogposts.github.io/2025/blog/scalable-mcts/) | 4,249 | 27 | 9 | 9 | 0 |
| [Understanding Model Calibration - A gentle introduction and visual exploration of calibration and the expected calibration error (ECE)](https://iclr-blogposts.github.io/2025/blog/calibration/) | 2,834 | 24 | 4 | 19 | 0 |
| [Why RoPE Struggles to Maintain Long-Term Decay in Long Sequences?](https://iclr-blogposts.github.io/2025/blog/pocp/) | 1,853 | 21 | 5 | 10 | 2 |
| [“I Am the One and Only, Your Cyber BFF”: Understanding the Impact of GenAI Requires Understanding the Impact of Anthropomorphic AI](https://iclr-blogposts.github.io/2025/blog/anthropomorphic-ai/) | 2,456 | 16 | 3 | 2 | 0 |

</details>
