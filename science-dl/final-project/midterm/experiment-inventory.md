# What we tried: an experiment-by-experiment story

Working research account, 15 November 2026. This is a way to choose the midterm check-in story, not the check-in itself. It follows the questions that led from the [proposal](../PROPOSAL.md) to the present results. The owner's research notebook supplied the early chronology; the linked experiment records supply the measurements. We group related runs rather than list every pilot, qualification, or infrastructure retry.

The common idea is to freeze a pretrained Qwen3 model, factor each chosen MLP weight matrix once, and learn how strongly to retain its singular components. One gate family learns a smooth prefix cutoff, close to LASER's hard rank truncation. The other learns a separate attenuation for each component. We compare both with the untouched base model and rank-one LoRA, then ask whether gates learned for one task help another. The eight task settings are CounterFact, FEVER, Bios Gender, Bios Profession, HotpotQA, WikidataQA, Epistemic, and TruthfulQA. Each retains its own evaluation metric.

## 1. Could the gates learn a known target?

Before treating any downstream gain as a discovery, we needed to know that gradients could fit the gates while leaving the model frozen. The notebook records small MNIST tests that perturbed a trained matrix and fitted both gate families to recover its behavior. We then made a controlled target inside Qwen3-0.6B and fitted gates using FineWeb examples under projection-matching and full-logit distillation objectives.

At least one configuration of each gate family met the predefined output-error bound for each objective. Some initializations failed, and near-perfect output recovery did not always identify every individual gate coordinate. The useful conclusion is that the mechanism can learn through a frozen language model; it is a feasibility result, not a claim that all gate values are uniquely recoverable. [Qwen recovery evidence](../experiments/gates/recovery-ticket010/README.md).

## 2. Was hard rank truncation a useful starting point?

LASER suggested that discarding a matrix's smaller singular components could improve a downstream task. We searched 588 hard-cutoff candidates over Qwen3-0.6B MLP matrices on CounterFact calibration. The untouched model scored 19.88%; the selected layer-27 `up_proj` cutoff scored 23.50%, a 3.62-point gain. [Search evidence](../experiments/laser/runs/2026-10-24-qwen3-0.6b-counterfact/README.md).

This gave us a concrete intervention to learn beyond. The number is a calibration result selected from the same search, so the experiment motivates a stronger method rather than proving held-out superiority.

## 3. Could separately learned interventions work together?

If useful changes were confined to one matrix, combining two learned interventions might undo their gains. We fitted independent and cutoff gates separately at layer 26 `down_proj` and layer 27 `up_proj`, installed the two saved interventions together without retraining, and then fitted a separate pair jointly. All comparisons used the same 2,631-prompt CounterFact development validation partition.

The base model scored 18.24%, and the LASER winner rescored there at 21.70%. Independent gates scored 25.88% and 27.71% alone, **31.13% together without retraining**, and 32.04% when fitted jointly. Smooth cutoffs reached 19.04% and 19.88% alone, 21.02% composed, and 21.51% jointly. The learned cutoff also lay near a low-loss region of a measured cutoff scan. The main observation is that two independently learned effects reinforced one another; joint optimization added a smaller gain. The notebook's suggestion that a prefix cutoff is too restrictive is plausible here, but the scan does not prove a general optimization limit. This partition had prior LASER matrix-selection access and was not an untouched test. [Single-matrix](../experiments/gates/task-learning/README.md), [composition](../experiments/gates/task-learning/composition/README.md), [joint-fit](../experiments/gates/task-learning/joint/README.md) evidence.

## 4. Would learning across the full MLP stack help further?

The two-matrix result led to a direct test across all 84 MLP matrices in Qwen3-0.6B. Only the gate parameters changed. On the same CounterFact development partition, the selected independent-gate model reached **48.19%**, while the cutoff model reached **25.92%**. The independent model fitted its training prompts much more closely (98.32% accuracy), but validation loss worsened after an early low even while training improved. [All-MLP evidence](../experiments/gates/task-learning/all-mlp/README.md).

Distributed learned attenuation clearly exceeded the one- or two-matrix interventions in this setting. It also exposed overfitting: more training progress was not automatically better validation behavior. Matrix coverage, initialization, and compute changed across these exploratory stages, so the progression is a motivation for the later controlled multi-task campaign, not a causal estimate of matrix count alone.

## 5. Would general-text training produce broadly useful gates?

Our proposal also considered learning from ordinary language modeling rather than task-specific answers. We fitted both gate families on FineWeb next-token loss and monitored the eight task settings, selecting checkpoints using LM validation loss. After an independent-gate continuation through one prepared pass, validation LM cross-entropy improved from 3.06071 for the base to 3.05276. The descriptive mixed-task macro rose only 0.79 points; CounterFact and historical TruthfulQA MC2 regressed while some other tasks improved. The cutoff's first-pass LM improvement was smaller (3.06071 to 3.06047). [First-pass](https://github.com/sunildkumar/nyu/blob/codex/ticket-020-fineweb-next-token-gate-training/science-dl/final-project/experiments/fineweb-next-token/RESULTS.md) and [continuation](https://github.com/sunildkumar/nyu/blob/codex/ticket-020-fineweb-next-token-gate-training/science-dl/final-project/experiments/fineweb-next-token/continuation/RESULTS.md) evidence.

Better language-model loss did not translate into a uniform downstream improvement. This made task-supervised fitting the central comparison. The macro mixes distinct task metrics and uses the old TruthfulQA MC2 score, so we treat it as a descriptive side result.

## 6. Did learned gates help beyond one dataset and one model size?

This is our main experiment. We fitted independent gates, smooth cutoffs, and rank-one LoRA separately for **each of eight tasks at Qwen3-0.6B, 1.7B, and 4B**: 72 accepted task/method/size fits. We assessed each selected checkpoint against its own untouched base on the same task. The full [72-cell score tables in PR 106](https://github.com/sunildkumar/nyu/pull/106) retain every score and trainable parameter count; the figure below shows method changes from each task's own base, in points.

![Full-fit independent-gate gains across all eight settings and three model sizes. Each cell is the change from that task's own base score in points; tasks retain different metrics.](figures/task-gains.png)

Independent gates improved on base and beat smooth cutoffs in **all 24 task-by-size comparisons**. Gains were large for WikidataQA and Epistemic, moderate for FEVER and Bios Profession, and smaller for HotpotQA. Bios Gender was already near its ceiling at larger sizes. LoRA often scored highest, but independent gates used about four to five times fewer learned parameters (86k–276k versus 344k–1.33m); cutoff used only 84–108, with some selected checkpoints still at initialization.

The breadth across tasks and sizes is the project result. It shows a tradeoff between flexible spectral gates and a very small cutoff parameterization. A pooled "accuracy" would hide task-specific metrics and ceiling effects; each cell has one selected seed, and tuning budgets differ across sizes.

## 7. Did the original TruthfulQA score match the task we trained?

TruthfulQA fitting asked for a true/false label, but MC2 measured a different probability-mass question. We defined a task-aligned score, `P(y)/(P(T)+P(F))`, averaged within each question and across 124 questions (855 statements).

We reran only the nine TruthfulQA method/size fits with this selection score; the other 63 accepted fits were unchanged. At 4B, base / independent / cutoff / LoRA scored 55.48 / 86.42 / 55.49 / 88.85%. The corrected measure shows large independent-gate and LoRA gains; we label this post-hoc result separately from MC2 and binary accuracy. [Audited current tables](https://github.com/sunildkumar/nyu/pull/106).

## 8. Did a gate learned on one task help other tasks?

We next tested whether an intervention was general or specialized. For each model size, we evaluated each of the 24 selected method/task checkpoints on all eight destinations, including its own source task: 192 cells per size, 576 in the original three-size grid. No transfer score was used to refit or select a checkpoint. The figure summarizes the mean change on the **other seven tasks** relative to each destination's own base, across all eight source tasks.

![Historical MC2-version mean off-diagonal transfer change for each method and model size. This descriptive summary mixes task-specific metrics and predates the TruthfulQA T/F correction.](figures/transfer-summary.png)

Strong own-task gains did not imply positive transfer. At 0.6B, independent gates averaged −0.39 points on other tasks, cutoff +1.03, and LoRA +1.44. At 1.7B and 4B, independent gates averaged −1.86 and −2.10 points, while cutoff averaged −3.11 and −4.09. Individual pairs could interfere much more than those small means suggest. This supports studying task specificity and interaction, not a universal claim that spectral attenuation helps every task. The original grid used TruthfulQA MC2; revised T/F transfer was paused before completion, so these aggregates are explicitly historical. [0.6B raw grid](../experiments/transfer/results.md), [cross-size summary](https://github.com/sunildkumar/nyu/blob/codex/scaling-progress-tables/science-dl/final-project/results/scaling-progress-summary-2026-10-31/main.tex).

\newpage

## 9. Do similar-looking gates have similar effects?

If two tasks prefer similar spectral changes, one might expect useful transfer between them. We compared gate-change patterns in the 0.6B transfer grid and then inspected their geometry within all 84 MLP matrices. The independent Bios Gender/Profession pair was the second closest of 21 task pairs by normalized pattern distance, yet its interventions regressed on each other's task. The larger geometry study retained 168 matrix/family comparisons and 336 views, with mixed evidence for stable task directions. [Gate-pattern analysis](../experiments/transfer/gate-analysis/results.md), [geometry study](../experiments/intervention-geometry/results.md).

The interesting negative result is that visual or numeric gate similarity did not reliably predict beneficial behavior. Current figures are descriptive and use one selected seed per task. We have evidence of task-dependent interventions, but not a map of semantic knowledge stored in singular directions.

## Where this leaves the question

We can tell a coherent story: controlled learnability checks made the method credible; CounterFact pilots showed why distributed independent gates were worth testing; the eight-task, three-size campaign established broad own-task gains; transfer and pattern analysis exposed their limits. Next steps are to finish the corrected TruthfulQA transfer grid, test variability across seeds, and compare spectral interventions with stronger matched baselines or causal controls. Those are plans, not completed results. Qualification scores, LR pilots, and failed/recovered attempts remain in the linked records and are not substituted for full-fit scores here.

The two figures are reproducible from [the plotting script](plot_story.py) and [pinned selected-score data](selected-scores.csv). The selected scores were transcribed from [PR 106 commit 55f8627](https://github.com/sunildkumar/nyu/commit/55f862746a27864c1054fba603fa3943786f352c); all 96 values were checked against its LaTeX tables. The transfer figure uses the historical cross-size summary at that same commit.
