---
layout: distill
title: "What Can a Language Model Learn by Turning Its Weights Down?"
description: >-
  Across 72 task-specific fits on three Qwen3 sizes, learning which weight
  components to weaken consistently beat learning a single cutoff and came
  close to rank-1 LoRA on average. We follow those edits across 576 task-to-task
  evaluations, then ask how much one gate can share across tasks.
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
  - name: "The 72-fit experiment"
  - name: "What happens on the other seven tasks?"
    subsections:
      - name: "Does a specialist still predict ordinary text?"
  - name: "One gate trained on eight tasks"
  - name: "Can attenuation transfer to a new task?"
    subsections:
      - name: "Do the methods change the same directions?"
  - name: "What does it cost to find a good gate?"
    subsections:
      - name: "What if we match the parameter budget?"
  - name: "What we learned"
  - name: "Methods and reproducibility"
  - name: "Full specialist results"
    subsections:
      - name: "Qwen3-0.6B specialist scores"
      - name: "Qwen3-1.7B specialist scores"
      - name: "Qwen3-4B specialist scores"
---

## What happens if we only turn weights down?

On WikidataQA, a factual question-answering benchmark, a pretrained Qwen3-4B model answered **52.32%** of the assessment questions correctly. We adapted it by learning which components of its weight matrices to weaken. Its score rose to **88.31%**. Learning one cutoff per matrix got **57.28%**, and rank-1 LoRA, a common way to add a small learned update to a frozen model, got **90.15%**. That is one task. We wanted to know how often this kind of improvement holds, and what happens to the model on the other tasks after we install the edit.

LASER gave us the starting idea. In some settings, removing the weakest singular components of a pretrained model's weight matrices improves performance <d-cite key="sharma2024laser"></d-cite>. Think of a matrix as a set of input-to-output transformations, each with a dial controlling its strength. LASER keeps the leading dials where they were and turns the rest off. We let the model learn how much to turn down each dial, while keeping its original pretrained parameters fixed.

We ran **72 task-specific fits across eight tasks and three model sizes**, then evaluated the selected edits across **576 training-task and evaluation-task combinations**, counting all methods and sizes. The edits were consistently useful on their own tasks. Moving an edit to another task was far less predictable. That contrast led to the final question. Can one shared edit serve several tasks at once?

## Where the gates learn to turn things down

Write the original matrix as $$W=U\operatorname{diag}(s)V^\top$$. Column $$v_i$$ reads a direction in the input, column $$u_i$$ writes a direction in the output, and $$s_i$$ sets the strength of that pair. We keep all three fixed and learn a multiplier $$g_i$$ for each pair.

$$
W_g = U\operatorname{diag}(s\odot g)V^\top.
$$

A gate value of one keeps the component at its original strength. A value near zero suppresses it. A **smooth cutoff** ties those values together so they decrease with position in the ordered spectrum. **Independent gates** can suppress a component and leave its neighbor open. Transformer² calls the general operation singular value fine-tuning (SVF) <d-cite key="sun2025transformer"></d-cite>. Our main experiments focus on attenuation. The released Transformer² default also uses bounded sigmoid multipliers, so the experiment is about what that constraint lets us test: the value of a flexible attenuation pattern, and whether the pattern can be shared.

{% include figure.liquid path="assets/img/2026-04-27-spectral-gates/gate-mechanism.png" class="img-fluid" alt="A hard cutoff drops the tail of the spectrum, a smooth cutoff attenuates it gradually, and independent gates attenuate scattered components." %}
<div class="caption">Figure 1. Three ways to set the strengths of the original singular components. These illustrative gate values explain the mechanisms.</div>

## The 72-fit experiment

We started with three dense Qwen3 Base checkpoints, at 0.6B, 1.7B, and 4B parameters <d-cite key="yang2025qwen3"></d-cite>. At each size we trained an **independent gate**, a **learned smooth cutoff**, and **rank-1 LoRA** separately on each of eight tasks. One fit therefore means one adaptation method trained for one task at one model size. We call the resulting task-trained intervention a *specialist*. Each method can adapt the same matrices in the model’s feed-forward blocks, commonly called MLPs. One *gate* means the whole bank of multipliers across those matrices. The original model weights are frozen throughout. Rank-1 LoRA instead adds a learned rank-one update to each of those matrices <d-cite key="hu2022lora"></d-cite>. We compare all three to the untouched checkpoint.

The tasks range from factual questions in CounterFact and WikidataQA to multi-hop questions in HotpotQA, claim verification in FEVER, biography classification in Bios Gender and Bios Profession, and the Epistemic Reasoning and TruthfulQA benchmarks. Fitting updates the adaptation parameters, validation selects a checkpoint, and assessment measures the selected checkpoint on separate examples. The table averages the eight task scores equally. TruthfulQA uses the probability of the correct true/false label after normalizing over the two labels, with each original question weighted equally.

| Qwen3 Base | Frozen base | Independent | Smooth cutoff | Rank-1 LoRA |
| --- | ---: | ---: | ---: | ---: |
| 0.6B | 45.94 | 74.41 | 57.19 | 74.47 |
| 1.7B | 54.30 | 76.92 | 61.48 | 78.18 |
| 4B | 58.98 | 79.98 | 63.59 | 81.34 |

{% include figure.liquid path="assets/img/2026-04-27-spectral-gates/specialist-gains.png" class="img-fluid" alt="Assessment gains over the frozen model by task, adaptation method, and Qwen3 size across all 72 specialist fits." %}
<div class="caption">Figure 2. Assessment gains over the frozen model, in percentage points. Each block shows eight tasks at one model size. The full score tables appear at the end.</div>

The pattern holds beyond WikidataQA. Independent gates scored higher than both the dense base and the smooth cutoff in **all 24 task–size comparisons**. An independent gate learns many more numbers than a cutoff, so this comparison establishes the advantage of the more flexible method in this setup. Across sizes, the gates' eight-task averages finished about **0.06, 1.26, and 1.36 points below rank-1 LoRA**, respectively, while using **a quarter as many trainable values** at 0.6B and 1.7B and **about a fifth as many** at 4B. At 4B, that is 276,480 gate values versus 1,327,104 LoRA parameters. The close averages conceal differences. At 4B, independent gates and LoRA both reached **100%** on Epistemic Reasoning, while HotpotQA rose only from **21.82% to 24.59%** with the gate. [Verified native assessment tables](https://github.com/sunildkumar/nyu/pull/106)

The comparison with a cutoff raises a narrower question. Does the learned gate benefit from putting its values on particular components, or would any ordering of those same values work? We tested this on one 0.6B CounterFact matrix. The learned ordering gave **5.33 nats per answer token** of fitting loss. Sorting the same values from the strongest singular component to the weakest raised loss to **6.07**, and three shuffles raised it to **6.13–6.39**. This check reused one fitted gate and its fitting prompts. It shows that placement mattered for that fit, and it leaves the large assessment comparison to Figure 2. [Component-assignment controls](https://github.com/sunildkumar/nyu/blob/main/science-dl/final-project/experiments/gates/task-learning/independent-full/README.md#experiment-5-component-assignment-controls)

TruthfulQA also taught us to check what the score rewards. The training objective asks for a true/false judgment on a statement. Our original checkpoint selection instead used MC2, which asks the model to put probability mass on correct answers among a question's candidate answers. We reran the nine TruthfulQA fits with selection aligned to the true/false objective. The scores above use that aligned metric. [TruthfulQA follow-up and scorer](https://github.com/sunildkumar/nyu/pull/114)

## What happens on the other seven tasks?

Take a gate fitted on CounterFact. Install that exact checkpoint and evaluate it on Bios Profession, with no further updates. Then compare to the untouched model on those same biographies. That is one **off-task transfer** measurement. We repeated this for every training task and evaluation task, for all three methods at all three sizes. Read a row of the grid as one adapted model tested in eight different ways. The diagonal is the task that supplied its fitting data. The other seven columns tell us what that edit did elsewhere. Across methods and sizes this gives 576 scores. The table averages the **56 off-task pairs per method and size**, using each evaluation block's own frozen-base control.

{% include figure.liquid path="assets/img/2026-04-27-spectral-gates/specialist-transfer-matrix.png" class="img-fluid" alt="Eight-by-eight transfer matrix for the 0.6B independent gates. Gains generally line up along the diagonal. The CounterFact row contains a 66.6-point drop on Bios Profession." %}
<div class="caption">Figure 3. One slice of the transfer grid. Each row is a single 0.6B independent gate, applied unchanged to each task in the columns. Outlines mark the same-task evaluations. The historical TruthfulQA gate selected its initialization, so that row measures the effect of the starting gate.</div>

| Mean off-task change (percentage points) | 0.6B | 1.7B | 4B |
| --- | ---: | ---: | ---: |
| Independent gates | −0.39 | −1.86 | −2.10 |
| Smooth cutoff | +1.03 | −3.11 | −4.09 |
| Rank-1 LoRA | +1.44 | −0.10 | −0.64 |

LoRA had the highest mean transfer score at each size. Independent gates hurt less on average than the cutoff at 1.7B and 4B, and the ordering reversed at 0.6B. A mean near zero can hide large individual regressions. Among the 0.6B independent gates’ 56 off-task pairs, 30 declined and six lost more than 10 points. The sharpest example is the upper part of Figure 3. The CounterFact gate took Bios Profession accuracy from **79.32% to 12.77%**, a **66.55-point drop**. In the very same row, WikidataQA gains **26.5 points**. One edit can help a second task and hurt a third. These transfer numbers are from the complete historical grid, which uses **MC2** for TruthfulQA. The headline specialist table uses the newer true/false metric. The strict exact shared-base check failed in parts of the historical grid, so the table preserves deltas against each block’s own control. [Transfer archive, heatmaps and baseline checks](https://github.com/sunildkumar/nyu/pull/108)

### Does a specialist still predict ordinary text?

A task edit can improve its own score and still make the model worse at predicting ordinary text. To measure that tradeoff, we took the selected Qwen3-0.6B independent gate and rank-1 LoRA checkpoint for each task and scored the same 2,048 held-out FineWeb documents. Both methods adapted the same 84 MLP projections, with 86,016 trainable parameters for the gates and 344,064 for LoRA. Each checkpoint was chosen on its own task before we measured FineWeb loss.

| Task used to fit the edit | Independent gates | Rank-1 LoRA |
| --- | ---: | ---: |
| CounterFact | +2.148 | +1.425 |
| WikidataQA | +0.719 | +0.364 |
| Bios Profession | +0.710 | +0.074 |
| Bios Gender | +0.475 | +0.022 |
| TruthfulQA T/F | +0.250 | +0.007 |
| FEVER | +0.235 | +0.015 |
| HotpotQA | +0.140 | +0.029 |
| Epistemic Reasoning | +0.069 | +0.003 |

*Change in next-token loss from the dense base (3.061 nats/token). A positive value means worse web-text prediction.*

Both methods raised FineWeb loss for all eight tasks, and the gates raised it more every time. The 95% paired document intervals were above zero for both methods’ increases and for the difference between them. CounterFact had the largest gap. The gate added **2.148 nats/token**, and LoRA added **1.425**. Both edits leave the pretrained weights intact, so removing the edit restores the dense model. [FineWeb results and paired intervals](https://github.com/sunildkumar/nyu/pull/146)

So a task-specific win gives us little guidance about whether to reuse that edit unchanged on another task. We tested two alternatives with different amounts of information.

| If we have… | What we try |
| --- | --- |
| Fitting examples for all eight tasks | Train one gate on all eight and compare it with the eight specialists. |
| Only checkpoints from the other tasks | Combine their gate values and evaluate the combination on the target. |

## One gate trained on eight tasks

Fitting a separate gate for each task makes the comparison easy. Each specialist can use all its dials for its own examples. To see what sharing costs, we trained a **single gate** with an equal number of single-task optimizer updates from each of the eight tasks. That gate is installed unchanged for every evaluation. For each model size, the joint and specialist runs adapt the same MLP matrices in the same frozen SVD basis.

| Qwen3 Base | Frozen base | One joint gate | Eight specialists | Joint minus specialists |
| --- | ---: | ---: | ---: | ---: |
| 0.6B | 45.92 | 73.51 | 74.39 | −0.88 pp |
| 1.7B | 54.28 | 75.58 | 76.90 | −1.32 pp |

The table uses the same equal-task score convention introduced above. These comparisons use the assessment examples shared with the specialist checkpoints.

{% include figure.liquid path="assets/img/2026-04-27-spectral-gates/joint-vs-specialist.png" class="img-fluid" alt="Paired joint-minus-specialist score differences for eight tasks at two model sizes, with HotpotQA among the largest losses at 1.7B." %}
<div class="caption">Figure 4. Difference between the joint and specialist gates on the same assessment examples. Intervals come from a paired bootstrap over assessment groups. They describe the evaluation of these fitted checkpoints.</div>

The average is useful because it puts a number on the cost of sharing one gate. The per-task plot shows where that number can mislead. At 1.7B, the joint gate scores **16.11%** on HotpotQA, below both the **16.42%** dense base and the **20.05%** specialist. WikidataQA and Bios Profession also lose ground relative to their specialists. The practical takeaway is that one gate is a plausible default when the average matters. If a specific task matters most, check that task.

One joint checkpoint stores the same number of learned values as one specialist, so storing it requires one eighth as many gate values as storing all eight specialists at the same size. We trained the joint and specialist runs with different total exposures. The results speak to sharing the learned intervention and its storage cost. We assess fitting compute separately. [Joint fit results, exposure and paired comparisons](https://github.com/sunildkumar/nyu/pull/139)

## Can attenuation transfer to a new task?

The joint gate could learn from every task. What if we arrived at a new task with only the gates we had already trained? For each target, such as FEVER, we build a gate from the other seven specialists and install it on the frozen model. Then we evaluate it on FEVER. The two Bios tasks use some of the same biographies. When we also removed the other Bios checkpoint, the median’s Bios Gender score rose from 87.68% to 89.37% and its Bios Profession score rose from 78.93% to 79.63%. The donor result therefore doesn’t depend on keeping that particular overlapping source.

Before trying to combine gates, we looked at how often individual components were turned down. Most dials stay open. Across the eight selected 0.6B specialists, **81.8%** of the learned values are at least 0.95, and **0.8%** are at most 0.05. The distributions have a pile-up near one and a much smaller low-weight tail. The vertical axis is logarithmic, which helps us see that tail without obscuring the imbalance. [Gate distribution measurements](https://github.com/sunildkumar/nyu/pull/134)

{% include figure.liquid path="assets/img/2026-04-27-spectral-gates/gate-weight-distributions.png" class="img-fluid" alt="Histograms of the selected gate weights for eight tasks and pooled together, on a logarithmic count axis." %}
<div class="caption">Figure 5. Final gate weights for eight Qwen3-0.6B specialists. The dashed line marks initialization at 0.99. The pooled panel contains 688,128 values.</div>

The low-weight tail tells us that strong suppression is rare. The next question is whether different tasks suppress the *same* components. Out of 86,016 components, **115** decreased by at least 0.05 in six or more tasks. A within-rank-band shuffle expected about **29**. Some attenuation repeats across tasks, but strong agreement is rare. [Shared attenuation analysis](https://github.com/sunildkumar/nyu/pull/134)

The simplest recipe takes the median donor decrease at each component and applies it to an all-open gate. We also try **sparse consensus**, which attenuates a component only if at least four donors lowered its gate by 0.05 or more, and a **union**, which turns a component off if any donor’s final weight is below 0.1. Shuffled controls move gate values within singular-rank bands, keeping the scale of the perturbation close to the original. Those controls ask whether *where* we put the attenuation matters, beyond how much we apply.

{% include figure.liquid path="assets/img/2026-04-27-spectral-gates/held-out-transfer.png" class="img-fluid" alt="Task-level changes versus dense base for donor median, sparse consensus, and any-donor union, including a sharp Bios Profession regression for the union." %}
<div class="caption">Figure 6. Score changes when the target's gate is excluded. Each point compares an intervention built from the other seven tasks with the dense 0.6B base on the same target examples.</div>

The donor median adds **1.99 points** on average, sparse consensus adds **2.78**, and the held-out union loses **0.34**. The contrast between tasks is larger than the contrast between these averages. Sparse consensus lifts WikidataQA from **31.70%** to **43.58%** while Epistemic Reasoning falls from **52.67%** to **46.67%**. The union lifts WikidataQA further but sends Bios Profession from **79.32%** to **38.86%**. For the median, moving the same attenuation to shuffled coordinates reduced the equal-task score by **1.43 points**. Sparse consensus scored **2.42 points** above its own mean shuffle. The exact positions matter in these comparisons. So does the choice of which donors to trust. The union takes a strong suppression from a single donor as sufficient reason to remove a component. The Bios Profession result shows the downside of doing that across thousands of components. [Median and shuffled controls](https://github.com/sunildkumar/nyu/pull/135) · [Sparse consensus and union comparisons](https://github.com/sunildkumar/nyu/pull/138)

### Do the methods change the same directions?

The positions of the strongly attenuated components are informative too. On CounterFact, we took the components with the lowest learned gate values in each matrix, using the same number as the LASER mask dropped. The mean overlap across the 84 matrices was **27.49%** of the components LASER dropped. Uniform, equal-size masks have an expected mean overlap of **26.27%**. The original global LASER winner was almost exactly at its own random expectation. This comparison describes the overlap of two edits on one task. It suggests that the learned gate spends its freedom on directions a simple tail cut would often leave open.

LoRA can make a different sort of change. In the original basis, we can ask how much its weight update changes the original $$v_i\to u_i$$ contribution using $$u_i^\top\Delta W v_i$$. Across seven tasks with nonzero learned LoRA updates, the median signed alignment with the learned gate change was **0.035–0.067**. LoRA also put **over 99.96%** of its squared update norm outside the paired directions. The paired directions occupy a tiny part of matrix space, so the high outside share is easy to achieve. The low alignment is what tells us that the direct changes to the original components rarely point the same way. [LASER overlap and LoRA direction analysis](https://github.com/sunildkumar/nyu/pull/144)

## What does it cost to find a good gate?

Training gates with gradients and searching for a LASER edit use compute in different ways. Our FEVER comparison gives the methods the same frozen 0.6B model and access to the same 84 MLP matrices. Composed LASER starts from the last block and tests seven retained ranks at each matrix, carrying forward edits that improve validation accuracy. Gates and both LoRA ranks learn from the fitting split. All methods use the same 2,617 validation examples, about 20% of the processed FEVER data, and accuracy on that set is the vertical axis.

The compute axis counts training forward and backward passes and optimizer work for the learned methods. For LASER it counts constructing and scoring candidates, since those scores drive the search. We track one-time SVD work separately and leave checkpoint scoring for the learned curves and final assessment passes off the axis. The comparison asks how much fitting or search compute gets us to a given score.

| FEVER method | Best validation accuracy | Assessment accuracy | Total fitting or search compute (PFLOPs) |
| --- | ---: | ---: | ---: |
| Independent gates | 79.21% | 80.24% | 2.432 |
| Rank-1 LoRA | 80.05% | 81.16% | 2.114 |
| Rank-8 LoRA | 80.86% | 79.94% | 2.127 |
| Composed LASER | 68.78% | 69.81% | 102.673 |

{% include figure.liquid path="assets/img/2026-04-27-spectral-gates/fever-compute.png" class="img-fluid" alt="The full FEVER comparison on a log-like compute axis. The three learned methods run to just over two PFLOPs. Composed LASER runs to about 103 PFLOPs and finishes at 68.78 percent validation accuracy." %}
<div class="caption">Figure 7. Full fitting and search budgets. Points show observed validation scores and lines trace the best score seen so far. Beyond 0.05 PFLOPs the horizontal axis is logarithmic.</div>

LASER kept **17 reductions** after scoring **588 candidates**. It reached **68.78%** validation accuracy after a search costing **102.67 PFLOPs**. All three learned methods surpassed that validation score within **2.5 PFLOPs**. This compares one full greedy LASER traversal with one run of each learned method on this FEVER split.

{% include figure.liquid path="assets/img/2026-04-27-spectral-gates/fever-shared-compute-budget.png" class="img-fluid" alt="FEVER validation accuracy within a shared compute budget for gates, rank-one and rank-eight LoRA, and composed LASER." %}
<div class="caption">Figure 8. A closer look at the compute range covered by all four runs. At 1 PFLOP, both LoRA ranks are ahead of the independent gate, and the LASER search has yet to reach its final incumbent.</div>

At **1 PFLOP**, the best validation accuracies so far were **78.95%** for gates, **80.02%** for rank-1 LoRA, **80.86%** for rank-8 LoRA, and **57.36%** for LASER. Rank-8 LoRA crossed 80% validation accuracy first, at **0.537 PFLOPs**. Rank-1 LoRA had the highest assessment accuracy, **81.16%**, on the previously monitored assessment split. The mean training costs were **12.16 TFLOPs per update** for gates and **10.57** and **10.63** for the two LoRA ranks. On this experiment, gradient fitting beat the composed search in both compute and accuracy, and the gates did not have a compute advantage over the LoRA baselines. [Final FEVER report, compute accounting, and verification](https://github.com/sunildkumar/nyu/blob/0058fddd2b93f5b307904e17161193ac8195f42b/science-dl/final-project/experiments/fever-compute/README.md)

### What if we match the parameter budget?

The rank-1 LoRA fit above learns four times as many parameters as the gate. To match the gate’s **86,016** parameters, we fitted rank-1 LoRA on **21 of the 84** matrices. We drew three subsets uniformly at random before fitting. All three used the same FEVER examples, training order, and checkpoint selection as the full-coverage comparisons.

| FEVER method | Matrices adapted | Assessment accuracy |
| --- | ---: | ---: |
| Rank-1 LoRA, three random placements | 21 each | 78.82%, 78.87%, 79.38% |
| Independent gate | 84 | 80.24% |
| Full-coverage rank-1 LoRA | 84 | 81.16% |

The matched LoRA placements averaged **79.02%**, about **1.22 points** below the independent gate. All three paired intervals against the gate included zero. This comparison shows what these two ways of spending the same parameter budget achieved on FEVER. It leaves open how a different placement strategy or task would change the result. [Parameter-matched results and paired intervals](https://github.com/sunildkumar/nyu/pull/147)

We also scored these four equal-budget FEVER checkpoints on the same held-out FineWeb documents. The independent gate raised next-token loss by **0.193 nats/token** relative to the dense base. The three LoRA placements raised it by **0.004 to 0.011 nats/token**. Every paired FineWeb interval for the gate-minus-LoRA difference was above zero. The gate had the higher FEVER point estimate in this comparison, with a larger cost on ordinary text. [Matched FineWeb results and paired intervals](https://github.com/sunildkumar/nyu/blob/1646195/science-dl/final-project/experiments/fineweb-retention/results.md#matching-the-parameter-budget-on-fever)

## What we learned

Learning which components to turn down produced large gains on many tasks, and the cutoff left much of that performance on the table. The transfer experiment showed the other side of that flexibility. An edit that works well for the task that shaped it can be a poor choice for a different task. Joint training found a useful compromise when all eight tasks were known in advance.

For a known mix of tasks, sharing is a reasonable starting point, and HotpotQA illustrates why the average still needs a per-task check. For a new task, the results point toward selecting donor edits more carefully. A shared gate learned from the tasks and a gate assembled from their specialists solve different problems.

## Methods and reproducibility

The supervised task fits minimize cross-entropy on the answer tokens. They use separate groups for fitting, validation, and assessment, so paraphrases of the same CounterFact fact stay together. Validation chooses the checkpoint by the task’s primary score, using validation answer loss to break ties. The base and selected checkpoints are scored with the same task evaluator. Three rows in the full tables retain the initial 4B cutoff, and 1.7B TruthfulQA does as well. An initialized gate can already change the model's score.

We ran one seed per configuration. The 0.6B and larger sweeps used different learning-rate selection procedures. The larger base models also have different starting scores, so the three points describe our setup without estimating a size-only effect. Joint and specialist comparisons match the assessment examples, while their fitting exposure and historical hardware can differ. The paired intervals resample assessment groups. The donor folds reuse checkpoints across targets, so the eight target effects are best read as a profile of where the edits help and hurt.

For the archived runs, the executable plans, checkpoint identities, and scoring code are linked from the [72-fit tables](https://github.com/sunildkumar/nyu/pull/106), [cross-scale analysis](https://github.com/sunildkumar/nyu/pull/108), and [joint experiment](https://github.com/sunildkumar/nyu/pull/139).

The CounterFact audit found **zero shared prompt or fact IDs** across the supervised fitting, selection, and assessment roles. Across distinct facts, **60 of 2,631** assessment prompts shared a normalized subject name with fitting. The dataset does not provide canonical subject IDs. All 2,631 of those assessment prompts had also appeared in the historical LASER calibration. That history matters when interpreting the CounterFact follow-ups and is why we used FEVER for the new compute comparison. [Executed-split audit](https://github.com/sunildkumar/nyu/pull/145)

We also tried giving the dials a wider range. In one 0.6B CounterFact pilot, attenuation alone reached **38.50%**, compared with **31.20%** when sign reversal was allowed and **29.65%** when amplification was allowed. This was a limited ablation on a previously monitored task. For this project it gave us a concrete reason to keep attention on what attenuation already buys. [Range pilot and clipping results](https://github.com/sunildkumar/nyu/pull/136)

The code repository contains the gate implementations, task scorers, experiment manifests, and scripts for reproducing the computations. The [course project repository](https://github.com/sunildkumar/nyu/tree/main/science-dl/final-project) and the linked experiment branches hold the detailed tables and source revisions. Plot inputs and commands for this draft are documented alongside the post. Large datasets and checkpoints live in the experiment archive. This course draft uses the [ICLR Blog Track template](https://iclr-blogposts.github.io/2026/submitting/) for the course deliverable.

## Full specialist results

Scores are on a 0–100 scale. Column headers give trainable parameters, including zero for the frozen base. † denotes an initialized cutoff selected at step zero. The three 4B FEVER scores use the accepted checkpoint evidence and controlled recovery, with the original replay failures retained in the source record.

### Qwen3-0.6B specialist scores

| Task | Frozen base | Independent (86,016) | Cutoff (84) | Rank-1 LoRA (344,064) |
| --- | ---: | ---: | ---: | ---: |
| CounterFact | 18.24 | 53.06 | 26.42 | 56.33 |
| FEVER | 52.29 | 79.99 | 69.04 | 81.11 |
| Bios Gender | 76.26 | 99.68 | 98.57 | 99.73 |
| Bios Profession | 79.32 | 91.28 | 82.73 | 91.70 |
| HotpotQA | 10.71 | 14.93 | 14.16 | 15.93 |
| WikidataQA | 31.70 | 82.18 | 55.61 | 86.86 |
| Epistemic | 52.67 | 99.33 | 60.33 | 92.00 |
| TruthfulQA T/F | 46.31 | 74.83 | 50.68 | 72.11 |

### Qwen3-1.7B specialist scores

| Task | Frozen base | Independent (172,032) | Cutoff (84) | Rank-1 LoRA (688,128) |
| --- | ---: | ---: | ---: | ---: |
| CounterFact | 23.15 | 56.21 | 33.68 | 61.16 |
| FEVER | 55.40 | 82.13 | 74.85 | 83.81 |
| Bios Gender | 98.44 | 99.75 | 99.19 | 99.76 |
| Bios Profession | 79.98 | 92.43 | 85.35 | 92.57 |
| HotpotQA | 16.42 | 20.05 | 17.56 | 21.73 |
| WikidataQA | 53.74 | 85.26 | 64.29 | 88.03 |
| Epistemic | 56.67 | 99.67 | 66.33 | 99.00 |
| TruthfulQA T/F | 50.62 | 79.87 | 50.61 † | 79.38 |

### Qwen3-4B specialist scores

| Task | Frozen base | Independent (276,480) | Cutoff (108) | Rank-1 LoRA (1,327,104) |
| --- | ---: | ---: | ---: | ---: |
| CounterFact | 28.58 | 63.47 | 41.96 | 66.86 |
| FEVER | 75.71 | 84.62 | 79.12 | 86.05 |
| Bios Gender | 99.41 | 99.76 | 99.41 † | 99.71 |
| Bios Profession | 79.53 | 92.71 | 85.35 | 93.20 |
| HotpotQA | 21.82 | 24.59 | 21.78 † | 25.91 |
| WikidataQA | 52.32 | 88.31 | 57.28 | 90.15 |
| Epistemic | 59.00 | 100.00 | 68.33 | 100.00 |
| TruthfulQA T/F | 55.48 | 86.42 | 55.49 † | 88.85 |
