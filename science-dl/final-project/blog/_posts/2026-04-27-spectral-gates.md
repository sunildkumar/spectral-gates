---
layout: distill
title: "Can One Spectral Gate Replace Eight Task-Specific Gates?"
description: >-
  A frozen language model can learn a task by turning down some of the
  components of its weights. We ask how much of that improvement one shared
  gate can retain across eight tasks, and what carries over to a task the
  gate never saw during fitting.
date: 2026-04-27
future: true
htmlwidgets: true
hidden: true
authors:
  - name: Sunil Kumar
    affiliations:
      name: New York University
bibliography: 2026-04-27-spectral-gates.bib
toc:
  - name: "What happens if we only turn weights down?"
  - name: "Where the gates learn to turn things down"
  - name: "One gate trained on eight tasks"
  - name: "Can attenuation transfer to a new task?"
    subsections:
      - name: "Do the methods change the same directions?"
  - name: "What does it cost to find a good gate?"
  - name: "What we learned"
  - name: "Methods and reproducibility"
---

## What happens if we only turn weights down?

A weight matrix in a language model usually looks like a wall of numbers. A singular value decomposition gives us a different way to read it. Think of the matrix as a collection of input-to-output transformations, each with a dial controlling its strength. What happens if we freeze those transformations and only let ourselves turn their dials down?

LASER gave us a reason to try this. It removes the weakest singular components in a selected weight matrix, and in some settings that improves task performance <d-cite key="sharma2024laser"></d-cite>. We wondered whether the order of those dials matters. If the useful edit is a cutoff, a single number can describe it. If the useful edits are scattered through the matrix, we need a separate dial for each component. Once we can learn those dials, we can ask a second question. **Do eight tasks need eight different sets of dials?**

Here is the short answer. A jointly trained gate finished within **0.88 points** of eight specialist gates at Qwen3-0.6B and **1.32 points** at 1.7B on our equal-task average. It had fitting examples from all eight tasks. When we left a task’s specialist out and built its gate from the other seven tasks’ saved gates, the gains were much smaller and some tasks got worse.

## Where the gates learn to turn things down

Write the original matrix as $$W=U\operatorname{diag}(s)V^\top$$. Column $$v_i$$ reads a direction in the input, column $$u_i$$ writes a direction in the output, and $$s_i$$ sets the strength of that pair. We keep all three fixed and learn a multiplier $$g_i$$ for each pair.

$$
W_g = U\operatorname{diag}(s\odot g)V^\top.
$$

A gate value of one keeps the component at its original strength. A value near zero suppresses it. A **smooth cutoff** ties those values together so they decrease with position in the ordered spectrum. **Independent gates** can suppress a component and leave its neighbor open. Transformer² calls the general operation singular value fine-tuning (SVF) <d-cite key="sun2025transformer"></d-cite>. Our main experiments focus on attenuation. The released Transformer² default also uses bounded sigmoid multipliers, so the experiment is about what that constraint lets us test: the value of a flexible attenuation pattern, and whether the pattern can be shared.

{% include figure.liquid path="assets/img/2026-04-27-spectral-gates/gate-mechanism.png" class="img-fluid" alt="A hard cutoff drops the tail of the spectrum, a smooth cutoff attenuates it gradually, and independent gates attenuate scattered components." %}
<div class="caption">Figure 1. Three ways to set the strengths of the original singular components. These illustrative gate values explain the mechanisms.</div>

In the supervised comparison, the independent gates outscored the smooth cutoff in all **24 task–size comparisons**. A separate multiplier per direction gives the model considerably more freedom. At 0.6B, the smooth cutoff learns 84 numbers and the independent gate learns 86,016. These are whole-method comparisons, so we interpret the gain as evidence in favor of the more flexible family. Rank-1 LoRA adds a low-rank weight change to the same MLP matrices <d-cite key="hu2022lora"></d-cite>. It learns 344,064 parameters at this size and often scores higher than the gates. The full tables show where it doesn't. [Supervised results across three sizes](https://github.com/sunildkumar/nyu/pull/106)

## One gate trained on eight tasks

Fitting a separate gate for each task makes the comparison easy. Each specialist can use all its dials for its own examples. To see what sharing costs, we trained a **single gate** with an equal number of single-task optimizer updates from each of the eight tasks. That gate is installed unchanged for every evaluation. For each model size, the joint and specialist runs adapt the same MLP matrices in the same frozen SVD basis.

| Qwen3 Base | Frozen base | One joint gate | Eight specialists | Joint minus specialists |
| --- | ---: | ---: | ---: | ---: |
| 0.6B | 45.92 | 73.51 | 74.39 | −0.88 pp |
| 1.7B | 54.28 | 75.58 | 76.90 | −1.32 pp |

The tasks cover distinct kinds of behavior. CounterFact and WikidataQA probe factual associations, HotpotQA asks questions that require combining evidence, and FEVER scores whether a claim is supported. Bios Gender and Bios Profession classify biographies. Epistemic Reasoning and TruthfulQA supply two different tests of how the model handles statements and answers. An equal-task average gives every task the same weight. Most are accuracy-like scores. For TruthfulQA we use the question-averaged probability of the correct true/false label after normalizing over those two labels. That score measures confidence in the correct label on a 0–100 scale, alongside the other tasks' accuracy scores.

{% include figure.liquid path="assets/img/2026-04-27-spectral-gates/joint-vs-specialist.png" class="img-fluid" alt="Paired joint-minus-specialist score differences for eight tasks at two model sizes, with HotpotQA among the largest losses at 1.7B." %}
<div class="caption">Figure 2. Difference between the joint and specialist gates on the same assessment examples. Intervals come from a paired bootstrap over assessment groups. They describe the evaluation of these fitted checkpoints.</div>

The average is useful because it puts a number on the cost of sharing one gate. The per-task plot shows where that number can mislead. At 1.7B, the joint gate scores **16.11%** on HotpotQA, below both the **16.42%** dense base and the **20.05%** specialist. WikidataQA and Bios Profession also lose ground relative to their specialists. The practical takeaway is that one gate is a plausible default when the average matters. If a specific task matters most, check that task.

One joint checkpoint stores the same number of learned values as one specialist, so storing it requires one eighth as many gate values as storing all eight specialists at the same size. We trained the joint and specialist runs with different total exposures. The results speak to sharing the learned intervention and its storage cost. We assess fitting compute separately. [Joint fit results, exposure and paired comparisons](https://github.com/sunildkumar/nyu/pull/139)

## Can attenuation transfer to a new task?

The joint gate could learn from every task. What if we arrived at a new task with only the gates we had already trained? For each target, such as FEVER, we build a gate from the other seven specialists and install it on the frozen model. Then we evaluate it on FEVER. The two Bios tasks share some biography inputs, so the median experiment also evaluates each Bios fold without the other Bios donor.

Before trying to combine gates, we looked at how often individual components were turned down. Most dials stay open. Across the eight selected 0.6B specialists, **81.8%** of the learned values are at least 0.95, and **0.8%** are at most 0.05. The distributions have a pile-up near one and a much smaller low-weight tail. The vertical axis is logarithmic, which helps us see that tail without obscuring the imbalance. [Gate distribution measurements](https://github.com/sunildkumar/nyu/pull/134)

{% include figure.liquid path="assets/img/2026-04-27-spectral-gates/gate-weight-distributions.png" class="img-fluid" alt="Histograms of the selected gate weights for eight tasks and pooled together, on a logarithmic count axis." %}
<div class="caption">Figure 3. Final gate weights for eight Qwen3-0.6B specialists. The dashed line marks initialization at 0.99. The pooled panel contains 688,128 values.</div>

The low-weight tail tells us that strong suppression is rare. The next question is whether different tasks suppress the *same* components. Out of 86,016 components, **115** decreased by at least 0.05 in six or more tasks. A within-rank-band shuffle expected about **29**. Some attenuation repeats across tasks, but strong agreement is rare. [Shared attenuation analysis](https://github.com/sunildkumar/nyu/pull/134)

In the earlier single-donor experiment, specialist gates were usually much more useful on their own task than on other tasks. The mean over all off-task transfers was close to the frozen base, even though some individual transfers helped a lot or did real damage. That made combining donors worth trying. [Original 0.6B transfer grid](https://github.com/sunildkumar/nyu/blob/main/science-dl/final-project/experiments/transfer/results.md)

The simplest recipe takes the median donor decrease at each component and applies it to an all-open gate. We also try **sparse consensus**, which attenuates a component only if at least four donors lowered its gate by 0.05 or more, and a **union**, which turns a component off if any donor’s final weight is below 0.1. Shuffled controls move gate values within singular-rank bands, keeping the scale of the perturbation close to the original. Those controls ask whether *where* we put the attenuation matters, beyond how much we apply.

{% include figure.liquid path="assets/img/2026-04-27-spectral-gates/held-out-transfer.png" class="img-fluid" alt="Task-level changes versus dense base for donor median, sparse consensus, and any-donor union, including a sharp Bios Profession regression for the union." %}
<div class="caption">Figure 4. Score changes when the target's gate is excluded. Each point compares an intervention built from the other seven tasks with the dense 0.6B base on the same target examples.</div>

The donor median adds **1.99 points** on average, sparse consensus adds **2.78**, and the held-out union loses **0.34**. The contrast between tasks is larger than the contrast between these averages. Sparse consensus lifts WikidataQA from **31.70%** to **43.58%** while Epistemic Reasoning falls from **52.67%** to **46.67%**. The union lifts WikidataQA further but sends Bios Profession from **79.32%** to **38.86%**. For the median, moving the same attenuation to shuffled coordinates reduced the equal-task score by **1.43 points**. Sparse consensus scored **2.42 points** above its own mean shuffle. The exact positions matter in these comparisons. So does the choice of which donors to trust. The union takes a strong suppression from a single donor as sufficient reason to remove a component. The Bios Profession result shows the downside of doing that across thousands of components. [Median and shuffled controls](https://github.com/sunildkumar/nyu/pull/135) · [Sparse consensus and union comparisons](https://github.com/sunildkumar/nyu/pull/138)

### Do the methods change the same directions?

The positions of the strongly attenuated components are informative too. On CounterFact, we took the components with the lowest learned gate values in each matrix, using the same number as the LASER mask dropped. The mean overlap across the 84 matrices was **27.49%** of the components LASER dropped. Uniform, equal-size masks have an expected mean overlap of **26.27%**. The original global LASER winner was almost exactly at its own random expectation. This comparison describes the overlap of two edits on one task. It suggests that the learned gate spends its freedom on directions a simple tail cut would often leave open.

LoRA can make a different sort of change. In the original basis, we can ask how much its weight update changes the original $$v_i\to u_i$$ contribution using $$u_i^\top\Delta W v_i$$. Across seven tasks with nonzero learned LoRA updates, the median signed alignment with the learned gate change was **0.035–0.067**. LoRA also put **over 99.96%** of its squared update norm outside the paired directions. The paired directions occupy a tiny part of matrix space, so the high outside share is easy to achieve. The low alignment is what tells us that the direct changes to the original components rarely point the same way. [LASER overlap and LoRA direction analysis](https://github.com/sunildkumar/nyu/pull/144)

## What does it cost to find a good gate?

Training gates with gradients and searching for a LASER edit use compute in different ways. Our FEVER comparison gives the methods the same frozen 0.6B model and access to the same 84 MLP matrices. Composed LASER starts from the last block and tests seven retained ranks at each matrix, carrying forward edits that improve validation accuracy. Gates and both LoRA ranks learn from the fitting split. All methods use the same 2,617 validation examples, about 20% of the processed FEVER data, and accuracy on that set is the vertical axis.

The compute axis counts training forward and backward passes and optimizer work for the learned methods. For LASER it counts constructing and scoring candidates, since those scores drive the search. We track one-time SVD work separately and leave checkpoint scoring for the learned curves and final assessment passes off the axis. The comparison asks how much fitting or search compute gets us to a given score.

{% include figure.liquid path="assets/img/2026-04-27-spectral-gates/fever-learned-compute.png" class="img-fluid" alt="FEVER validation accuracy versus fitting FLOPs for independent gates and rank-one and rank-eight LoRA. The rank-eight run reaches eighty percent first." %}
<div class="caption">Figure 5. Completed learned methods on FEVER. Points are observed checkpoints and lines trace best validation accuracy so far. The dotted line marks 1 PFLOP. The composed LASER curve is pending.</div>

At **1 PFLOP** of fitting compute, the best observed validation accuracy was **78.95%** for gates, **80.02%** for rank-1 LoRA, and **80.86%** for rank-8 LoRA. Rank-8 improved fastest on validation, but rank-1 LoRA had the highest observed assessment accuracy of the three at **81.16%**. The distinction matters. The curve tells us how quickly a method finds a promising checkpoint, and assessment tells us how well that selected checkpoint carries over to different examples. The completed LASER search will tell us where the composed rank reductions land as the search spends more compute. [FEVER fitting results and search protocol](https://github.com/sunildkumar/nyu/pull/142)

| Draft insert | Evidence to add before finalizing |
| --- | --- |
| **Composed LASER curve** | Add the completed search alongside the three learned curves, then report its final validation and assessment scores. |
| **Equal parameter budget** | Add the three FEVER runs that put rank-1 LoRA on 21 randomly selected matrices and match the all-MLP gate's 86,016 trainable parameters. Report the individual scores and mean. [Parameter-matched LoRA](https://github.com/sunildkumar/nyu/pull/147) |
| **General text after adaptation** | Add the matched FineWeb next-token loss deltas for frozen base and the already-trained task-specific gates. A rise in loss would show a cost on that text distribution. [FineWeb follow-up](https://github.com/sunildkumar/nyu/pull/146) |

## What we learned

The result that surprised us was how little the average moved when we replaced eight specialists with one jointly trained gate. It was tempting to read that as evidence that the specialists had all learned the same edit. The donor experiments show why that would be too quick. A single gate can accommodate several tasks during fitting even if their independently learned edits transfer unevenly.

For a known mix of tasks, sharing is a reasonable starting point, and HotpotQA illustrates why the average still needs a per-task check. For a new task, the results point toward selecting donor edits more carefully. A shared gate learned from the tasks and a gate assembled from their specialists solve different problems.

## Methods and reproducibility

The supervised comparison covers Qwen3-0.6B, 1.7B, and 4B Base <d-cite key="yang2025qwen3"></d-cite>. The joint fits use the two smaller sizes. All keep the base weights frozen and use supervised answer-token loss for the task fits. The task tables report selected-checkpoint scores on assessment examples held out from fitting and selection in the reported runs. Fitting examples drive gradient updates. Validation selects a saved step, and assessment measures the selected intervention. Some assessment sets had been monitored during earlier work. Where we compare against archived specialist results, we match the assessment examples and scoring protocol and record the execution hardware in the underlying reports. Each reported fit uses one training seed. Paired intervals reflect resampling of assessment groups, and the different held-out task folds share donors.

The CounterFact audit found **zero shared prompt or fact IDs** across the supervised fitting, selection, and assessment roles. Across distinct facts, **60 of 2,631** assessment prompts shared a normalized subject name with fitting. The dataset does not provide canonical subject IDs. All 2,631 of those assessment prompts had also appeared in the historical LASER calibration. That history matters when interpreting the CounterFact follow-ups and is why we used FEVER for the new compute comparison. [Executed-split audit](https://github.com/sunildkumar/nyu/pull/145)

We also tried giving the dials a wider range. In one 0.6B CounterFact pilot, attenuation alone reached **38.50%**, compared with **31.20%** when sign reversal was allowed and **29.65%** when amplification was allowed. This was a limited ablation on a previously monitored task. For this project it gave us a concrete reason to keep attention on what attenuation already buys. [Range pilot and clipping results](https://github.com/sunildkumar/nyu/pull/136)

The code repository contains the gate implementations, task scorers, experiment manifests, and scripts for reproducing the computations. The [course project repository](https://github.com/sunildkumar/nyu/tree/main/science-dl/final-project) and the linked experiment branches hold the detailed tables and source revisions. Plot inputs and commands for this draft are documented alongside the post. Large datasets and checkpoints live in the experiment archive. This course draft uses the [ICLR Blog Track template](https://iclr-blogposts.github.io/2026/submitting/) for the course deliverable.
