---
layout: distill
title: "Spectral Gates: Fine-Tuning by Attenuation"
description: "Can we improve a language model simply by weakening parts of its weight matrices? I explore two ways to learn which singular directions to attenuate through gradient descent. Across eight tasks and three model sizes, the better of these approaches recovers 96.4% of the average performance improvement achieved by rank-1 LoRA using roughly a quarter of the trainable parameters, but leads to greater forgetting."
date: 2026-12-15
future: true
htmlwidgets: true
tags: deep-learning spectral-gates
categories: final-project
bibliography: 2026-12-15-sdk9751-spectral-gates.bib

authors:
  - name: Sunil Kumar
    affiliations:
      name: New York University

toc:
  - name: Introduction
  - name: Initial Exploration
  - name: Method
  - name: Results
  - name: Related Work
  - name: Limitations
  - name: Conclusion
  - name: AI Disclosure
  - name: References
  - name: Appendix
---

**Code and experiments:** [GitHub](https://github.com/sunildkumar/spectral-gates)

## Introduction
Throwing away some of the smallest singular values in a language model’s weight matrix can improve its answers. Sharma et al. call this approach LASER, short for layer-selective rank reduction <a href="#sharma2024laser"><d-cite key="sharma2024laser"></d-cite></a>. To decide where to intervene and how much rank to remove, LASER iteratively tests different cutoffs on different weight matrices, scoring each proposed intervention on a validation set. The greedy search keeps interventions that improve the validation score and evaluates subsequent edits on the model it has already modified.

While their method proved to be effective across many different models and tasks, I saw a few limitations to explore:
1. Each singular direction is either kept at full strength or removed entirely. Could interventions that merely attenuate a singular direction be more effective?
2. Within a matrix, LASER finds a single cutoff. This means if it removes a direction, it must remove every direction with a smaller singular value. What if the optimal intervention suppresses middle-ranked directions while keeping smaller ones?
3. Each candidate edit requires a pass over the validation set. Could gradient descent find an edit that works as well with less compute?

## Initial Exploration
To begin exploring these ideas, I started by asking whether edits that improve accuracy also lower the loss I’d use for training. I tested each of the 588 edits LASER would have considered on Qwen3-0.6B Base, trying seven cutoffs on each of its 84 MLP projections. I applied each edit separately to the original model and measured both answer accuracy and answer cross-entropy on ~13,000 examples from the CounterFact benchmark <a href="#meng2022counterfact"><d-cite key="meng2022counterfact"></d-cite></a>, which I use to evaluate the model’s ability to recall factual knowledge. In [Figure 1](#figure-1), I plot the results of this experiment. Most edits worsened both loss and accuracy or improved one at the expense of the other. However, ~10% of the tested edits improved both metrics, which gave me sufficient confidence that I might be able to find LASER-like interventions via gradient descent.


<style>
#figure-1 figcaption, #figure-2 figcaption, #figure-3 figcaption { color: var(--global-text-color); }
</style>

<div id="figure-1">
{% include figure.liquid path="assets/img/2026-12-15-sdk9751-spectral-gates/laser-loss-vs-accuracy.png" class="img-fluid" caption="<strong>Figure 1.</strong> Changes in answer loss and accuracy for 588 LASER edits on CounterFact." %}
</div>
 

## Method
Recall that singular value decomposition lets us write a weight matrix $$W$$ as $$U\operatorname{diag}(\sigma)V^\top$$. Each singular value $$\sigma_i$$ controls how strongly the matrix maps one input direction $$v_i$$ to its corresponding output direction $$u_i$$. LASER removes components by setting $$\sigma_i$$ to 0. Instead, what if we could learn how much to attenuate each singular direction? To try this, I multiply each singular value $$\sigma_i$$ by a learnable gate $$g_i \in [0,1]$$:

$$
W_g = U\operatorname{diag}(g_1\sigma_1,\ldots,g_r\sigma_r)V^\top.
$$

A gate of 1 keeps the component at full strength, a gate of 0 removes it, and values in between weaken it. I test two ways of setting these gates.

**Smooth cutoff.** To approximate LASER’s hard cutoff, I learn a single smooth cutoff per matrix. I sort the singular values from largest to smallest and index them by $$i$$, starting at 1. A learned scalar $$b$$ sets the cutoff position $$c$$, and a sigmoid turns that cutoff into a gate for each component.

$$
c = C\,s(b), \qquad g_i = s\!\left(\frac{c-i}{T}\right),
\qquad s(x)=\frac{1}{1+e^{-x}}.
$$

Here $$C$$ is a fixed upper bound on the cutoff, and $$T$$ controls how sharply the gates attenuate around it. Moving the cutoff changes how many components are kept near full strength. In practice, I set $$T=r/32$$, where $$r$$ is the number of singular components in the matrix. I wanted training to start near the original model. As a result, I set the upper bound to $$C=r+2T\log(99)$$ and initialize the cutoff at $$c=r+T\log(99)$$. This puts the smallest gate at 0.99 at initialization, so every component starts nearly fully retained. By construction, gate values decrease with rank, so a smaller singular value can never get a larger gate value than a larger singular value. As $$T$$ approaches zero, the transition approaches LASER’s hard cutoff. In the demo below, adjust $$b$$ to move the cutoff and $$T$$ to change the sharpness of the transition. To reiterate, this approach only requires one learnable parameter per matrix.

<div style="margin-bottom: 2rem;">
  <iframe
    src="{{ '/assets/html/2026-12-15-sdk9751-spectral-gates/smooth-cutoff.html' | relative_url }}"
    title="Interactive smooth cutoff gates"
    width="100%"
    height="520"
    style="border: 0;"
    loading="lazy"
  ></iframe>
</div>



**Independent gates.** The smooth cutoff always gives larger singular values larger weights. What if this inductive bias is incorrect? Perhaps arbitrary singular values are harmful to the model's performance. I give each singular value its own learned parameter $$a_i$$ and set its gate to

$$
g_i = s(a_i), \qquad i=1,\ldots,r.
$$

I initialize each $$a_i$$ at $$\log(99)$$, so every gate starts at 0.99. This gives the model one trainable parameter per singular value. Below, in [Figure 2](#figure-2), I provide a toy illustration of three ways to attenuate a weight matrix. 

<div id="figure-2">
{% include figure.liquid path="assets/img/2026-12-15-sdk9751-spectral-gates/gate-mechanism.png" class="img-fluid" alt="A hard cutoff drops the tail of the spectrum, a smooth cutoff weakens it gradually, and independent gates weaken individual components." caption="<strong>Figure 2.</strong> Hard cutoff (LASER), smooth cutoff, and independent gates on a toy spectrum." %}
</div>

**Model family.**  I test both gate variants on three dense models from the Qwen3 Base model family: 0.6B, 1.7B, and 4B parameters <a href="#yang2025qwen3"><d-cite key="yang2025qwen3"></d-cite></a>. This allows me to examine how the interventions perform across model sizes within my relatively modest compute budget. I chose base models that had undergone pretraining only over instruction fine-tuned or post-trained checkpoints to be consistent with the types of models examined in LASER.

**Task selection.** I use the eight language tasks evaluated in LASER <a href="#sharma2024laser"><d-cite key="sharma2024laser"></d-cite></a> ([Table 1](#table-1)).

<div id="table-1" class="table-responsive">
  <table class="table table-sm">
    <caption style="caption-side: top; color: var(--global-text-color);"><strong>Table 1.</strong> Tasks used to evaluate the gates.</caption>
    <thead>
      <tr><th scope="col">Task</th><th scope="col">What the model does</th></tr>
    </thead>
    <tbody>
      <tr><th scope="row">CounterFact <a href="#meng2022counterfact"><d-cite key="meng2022counterfact"></d-cite></a></th><td>Complete a factual prompt about an entity.</td></tr>
      <tr><th scope="row">FEVER <a href="#thorne2018fever"><d-cite key="thorne2018fever"></d-cite></a></th><td>Judge whether a factual claim is true or false.</td></tr>
      <tr><th scope="row">Bios Gender <a href="#dearteaga2019bios"><d-cite key="dearteaga2019bios"></d-cite></a></th><td>Predict a person's gender from their biography.</td></tr>
      <tr><th scope="row">Bios Profession <a href="#dearteaga2019bios"><d-cite key="dearteaga2019bios"></d-cite></a></th><td>Predict a person's occupation from their biography.</td></tr>
      <tr><th scope="row">HotpotQA <a href="#yang2018hotpotqa"><d-cite key="yang2018hotpotqa"></d-cite></a></th><td>Answer questions that require connecting multiple facts.</td></tr>
      <tr><th scope="row">WikidataQA <a href="#srivastava2023bigbench"><d-cite key="srivastava2023bigbench"></d-cite></a></th><td>Answer factual questions based on Wikidata relations.</td></tr>
      <tr><th scope="row">Epistemic Reasoning <a href="#srivastava2023bigbench"><d-cite key="srivastava2023bigbench"></d-cite></a></th><td>Reason about what people know in a short scenario.</td></tr>
      <tr><th scope="row">TruthfulQA <a href="#lin2022truthfulqa"><d-cite key="lin2022truthfulqa"></d-cite></a></th><td>Judge whether a candidate answer is truthful.</td></tr>
    </tbody>
  </table>
</div>

**Which weight matrices do I adapt?** I apply each intervention to the three projection matrices in each MLP block: `gate_proj`, `up_proj`, and `down_proj`. This covers 84 matrices at 0.6B and 1.7B parameters, and 108 at 4B parameters. The model's attention projections stay unchanged. I focus on MLP projections because they were where LASER found its most consistent gains <a href="#sharma2024laser"><d-cite key="sharma2024laser"></d-cite></a>.

**Training procedure.** I keep the pretrained weights frozen and use Adam <a href="#kingma2015adam"><d-cite key="kingma2015adam"></d-cite></a> to train only the gate parameters, minimizing cross-entropy on the answer tokens. I train for up to four epochs with early stopping on the task’s validation metric, then evaluate the best validation checkpoint on a separate held-out split. For my main results (below), I fit each method separately on each task. Subsequent experiments explore training on more than one dataset.

**Baseline comparisons.** I compare both gate variants with the base model and rank-1 <span style="white-space: nowrap;">LoRA <a href="#hu2022lora"><d-cite key="hu2022lora"></d-cite></a>.</span> Like the gates, rank-1 LoRA keeps the pretrained weights frozen. For each weight matrix, it learns two vectors and adds their outer product to the original matrix. This constrains the update to a single output direction per matrix. I train LoRA using the same early-stopping rule and epoch cap as the gates, but the methods differ in trainable parameter count and compute (see [Table 2](#table-2) for parameter counts). I revisit the comparison in two later experiments, one at equal compute and one at equal trainable parameter counts.

<div id="table-2" class="table-responsive">
  <table class="table table-sm">
    <caption style="caption-side: top; color: var(--global-text-color);"><strong>Table 2.</strong> Trainable parameters per intervention. </caption>
    <thead>
      <tr><th scope="col">Qwen3 Base size</th><th scope="col" class="text-end">Smooth cutoff</th><th scope="col" class="text-end">Independent gates</th><th scope="col" class="text-end">Rank-1 LoRA</th></tr>
    </thead>
    <tbody>
      <tr><th scope="row">0.6B</th><td class="text-end">84</td><td class="text-end">86,016</td><td class="text-end">344,064</td></tr>
      <tr><th scope="row">1.7B</th><td class="text-end">84</td><td class="text-end">172,032</td><td class="text-end">688,128</td></tr>
      <tr><th scope="row">4B</th><td class="text-end">108</td><td class="text-end">276,480</td><td class="text-end">1,327,104</td></tr>
    </tbody>
  </table>
</div>


## Results

### Main result
Overall, both gate variants improved the average held-out score across the eight tasks at every model size ([Table 3](#table-3)). However, it is clear that the independent gate variant outperformed the LASER-like smooth cutoff version, yielding 2.5–4.6× the smooth cutoff’s average gain over the base model. Across all 24 task–size comparisons, independent gates improved the held-out score by 24.03 points on average, compared with 24.92 for rank-1 LoRA. Independent gates therefore recovered 96.4% of LoRA’s average improvement while using 21–25% as many trainable parameters.

<div id="table-3" class="table-responsive" style="margin-bottom: 2rem;">
  <table class="table table-sm">
    <caption style="caption-side: top; color: var(--global-text-color);"><strong>Table 3.</strong> Mean change in held-out score from the base model. The eight tasks are weighted equally.</caption>
    <thead>
      <tr><th scope="col">Qwen3 Base size</th><th scope="col" class="text-end">Smooth cutoff</th><th scope="col" class="text-end">Independent gates</th><th scope="col" class="text-end">Rank-1 LoRA</th></tr>
    </thead>
    <tbody>
      <tr><th scope="row">0.6B</th><td class="text-end">+11.26</td><td class="text-end">+28.47</td><td class="text-end">+28.53</td></tr>
      <tr><th scope="row">1.7B</th><td class="text-end">+7.18</td><td class="text-end">+22.62</td><td class="text-end">+23.88</td></tr>
      <tr><th scope="row">4B</th><td class="text-end">+4.61</td><td class="text-end">+21.00</td><td class="text-end">+22.36</td></tr>
    </tbody>
  </table>
</div>


In [Figure 3](#figure-3), I report the results more granularly, by task, adaptation method, and model size. 


<div id="figure-3">
{% include figure.liquid path="assets/img/2026-12-15-sdk9751-spectral-gates/specialist-gains.png" class="img-fluid" alt="Three horizontal grouped bar charts show the change from the base model for smooth cutoff, independent gates, and rank-1 LoRA on eight tasks at 0.6B, 1.7B, and 4B." caption="<strong>Figure 3.</strong> Improvement in performance on held-out data relative to the base model, by task, adaptation method, and model size." %}
</div>

**Smooth cutoff results.** I was relatively impressed by the performance of this method, as despite only requiring 84-108 parameters, gradient descent was able to find solutions that could substantially improve performance on select datasets at all model scales, like WikidataQA. However, it is clear that performance is inconsistent and dependent on the task. At 4B, three tasks stayed essentially at their base-model scores: Bios Gender, HotpotQA, and TruthfulQA. For Bios Gender, there was little room to improve: the 4B base model was already at 99.41% accuracy. Also, concerningly, the smooth cutoff’s average gain over the base model fell by 59% from 0.6B to 4B, compared with 26% for independent gates and 22% for LoRA. This might mean that this approach does not scale well.

**Independent gates results.** Independent gates outperformed both the base model and the smooth cutoff in all 24 task–size comparisons. Independent gates use more trainable parameters than the smooth cutoff, so their advantage could come from being able to attenuate singular values out of singular-value order, from having more parameters, or from both. The size of the gain still depended on the task. For example, independent gates improved CounterFact by about 33–35 points across the three model sizes, while HotpotQA improved by only about 3–4 points. Given these results, I focus on independent gates in most of the experiments that follow.

**Weaknesses.** While I find these results reasonably convincing, I think they could be improved. Due to limited compute and time, I was only able to conduct each training run once. Repeating the experiment multiple times would allow for a greater understanding of the reliability of each method. Additionally, including higher-rank LoRA and full fine-tuning as baselines in the main experiment would help establish how competitive spectral gates are across tasks and model sizes.

### Which singular components do the gates attenuate?

[Figure 4](#figure-4) shows how much each method attenuates the singular components on Qwen3-0.6B Base, pooling all eight tasks. At each gate value on the horizontal axis, the curve gives the fraction of components with a gate at or below that value. Both curves rise steeply near 1. About 82% of components retain at least 95% of their original strength with independent gates, and about 89% do with the smooth cutoff. The smooth cutoff also nearly shuts off more components. About 6.8% retain 5% of their original strength or less, compared with 0.8% for independent gates. Independent gates use intermediate values more often ([Table 4](#table-4)).

<div id="figure-4" class="row justify-content-center">
  <div class="col-sm-12">
    {% include figure.liquid path="assets/img/2026-12-15-sdk9751-spectral-gates/learned-gate-cdf-comparison.png" class="img-fluid" alt="Cumulative distributions of independent and smooth cutoff gate multipliers across eight tasks" %}
    <div class="caption" style="color: var(--global-text-color);"><strong>Figure 4.</strong> Cumulative distributions of learned gate multipliers for Qwen3-0.6B Base, pooling eight tasks. Dashed lines mark multipliers of 0.05 and 0.95.</div>
  </div>
</div>

<div id="table-4" class="table-responsive">
  <table class="table table-sm">
    <caption style="caption-side: top; color: var(--global-text-color);"><strong>Table 4.</strong> Distribution of learned gate multipliers across eight tasks on Qwen3-0.6B Base.</caption>
    <thead>
      <tr><th scope="col">Method</th><th scope="col" class="text-end">Nearly off<br>≤ 0.05</th><th scope="col" class="text-end">Partially weakened<br>&gt; 0.05 and &lt; 0.95</th><th scope="col" class="text-end">Nearly open<br>≥ 0.95</th></tr>
    </thead>
    <tbody>
      <tr><th scope="row">Smooth cutoff</th><td class="text-end">6.8%</td><td class="text-end">4.2%</td><td class="text-end">89%</td></tr>
      <tr><th scope="row">Independent gates</th><td class="text-end">0.81%</td><td class="text-end">17.39%</td><td class="text-end">81.79%</td></tr>
    </tbody>
  </table>
</div>

[Figure 5](#figure-5) shows where in the spectrum that attenuation happens. Within each matrix, I order the singular values from largest to smallest and average the gate values, $$g_i$$, in groups of 32 ranks across matrices and tasks. As expected from its design, the smooth cutoff concentrates attenuation at the small end of the spectrum. Its mean gate is about 0.99 for the largest quarter of singular values and 0.80 for the smallest quarter. Independent gates average about 0.94 throughout the spectrum. The two figures together show that independent gates can strongly suppress individual components even though their mean gate value is similar across ranks.

<div id="figure-5" class="row justify-content-center">
  <div class="col-sm-12">
    {% include figure.liquid path="assets/img/2026-12-15-sdk9751-spectral-gates/learned-gate-attenuation-by-rank.png" class="img-fluid" alt="Mean gate value from 0 to 1 by singular-value rank, from largest to smallest, for independent gates and smooth cutoff" %}
    <div class="caption" style="color: var(--global-text-color);"><strong>Figure 5.</strong> Mean gate value by singular-value rank for Qwen3-0.6B Base, pooling 84 MLP matrices per task across eight tasks.</div>
  </div>
</div>

### Do gates trained on one task transfer to others?
So far, I’ve evaluated each set of gates on the task it was trained on. However, it is unclear if the gates are learning attenuations that generally improve performance on various language modeling tasks or learning attenuations that are task specific. To test this, I evaluate each trained intervention on the other seven tasks without retraining and measure how much each score changes relative to the base model.

In [Figure 6](#figure-6), I average those changes across the 56 training–evaluation pairs for each method and model size. Seven of the nine method–size combinations hurt performance on average, with smooth cutoff and rank-1 LoRA at 0.6B being the only exceptions. Average transfer performance declined as model size increased. In the appendix, I include heatmaps that document each transfer evaluation [result](#transfer-heatmaps). From this data, I found some results that tell an interesting story.

<div id="figure-6" class="row justify-content-center">
  <div class="col-sm-12">
    {% include figure.liquid path="assets/img/2026-12-15-sdk9751-spectral-gates/transfer-mean-by-size.png" class="img-fluid" alt="Mean score changes on other tasks by model size for smooth cutoff, independent gates, and rank-1 LoRA" %}
    <div class="caption" style="color: var(--global-text-color);"><strong>Figure 6.</strong> Average cross-task transfer performance relative to the base model across all 56 training–evaluation task pairs. The dashed line indicates zero change from the base model.</div>
  </div>
</div>


[Table 5](#table-5) shows three pairs where I expected some transfer. CounterFact and WikidataQA both ask the model to recall facts, and gates trained on either task improved the other at all three sizes. I also expected some transfer in both directions between HotpotQA and WikidataQA because both ask the model to recall facts without supporting passages. The transfer was asymmetric. HotpotQA gates improved WikidataQA at all three sizes. In the reverse direction, HotpotQA scores barely changed at 0.6B and dropped at 1.7B and 4B. As another comparison, Bios Gender and Bios Profession use the same biographies as input text, but ask for different labels. At 0.6B and 1.7B, transferring between them hurt in both directions. At 4B, the gender gates helped profession prediction, while the reverse had essentially no effect. These results suggest that transfer depends more on the task than on the inputs, and even closely related tasks do not necessarily transfer well.

<div id="table-5" class="table-responsive">
  <table class="table table-sm">
    <caption style="caption-side: top; color: var(--global-text-color);"><strong>Table 5.</strong> Selected transfers for independent gates. Values show the change from the base model in points.</caption>
    <thead>
      <tr><th scope="col">Train on</th><th scope="col">Evaluate on</th><th scope="col">0.6B</th><th scope="col">1.7B</th><th scope="col">4B</th></tr>
    </thead>
    <tbody>
      <tr><td>CounterFact</td><td>WikidataQA</td><td>+26.49</td><td>+15.82</td><td>+23.87</td></tr>
      <tr><td>WikidataQA</td><td>CounterFact</td><td>+19.60</td><td>+19.34</td><td>+16.51</td></tr>
      <tr><td>HotpotQA</td><td>WikidataQA</td><td>+22.23</td><td>+10.60</td><td>+12.94</td></tr>
      <tr><td>WikidataQA</td><td>HotpotQA</td><td>−0.18</td><td>−3.18</td><td>−7.12</td></tr>
      <tr><td>Bios Gender</td><td>Bios Profession</td><td>−6.49</td><td>−3.94</td><td>+7.46</td></tr>
      <tr><td>Bios Profession</td><td>Bios Gender</td><td>−13.92</td><td>−6.49</td><td>0.00</td></tr>
    </tbody>
  </table>
</div>

### Can gates learn a generalized solution?
We've established that gates trained on a single task do not reliably improve performance on other tasks. Would the gates generalize better if I trained them on all eight tasks at once? To study this, I fit one set of independent gates for each model size. I alternate between the eight tasks, giving each the same number of optimizer updates. This means smaller datasets are sampled more frequently relative to their size. I train with early stopping on validation score and a maximum training budget equivalent to four passes over the combined training set. I then select one checkpoint by average validation score across the eight tasks and evaluate it on held-out data.


[Table 6](#table-6) compares one shared set of gates with the base model and with gates trained separately for each task. [Figure A4](#figure-a4) shows the comparison for each task. One shared set of gates retained 98.8%, 98.3%, and 96.9% of the average held-out score of the task-specific gates at 0.6B, 1.7B, and 4B, respectively. Interestingly, the gap between shared and task-specific gates grew with model size. One set of gates can do nearly as well as eight separate sets on the tasks it was trained on. Does that performance carry over to tasks it never saw during training?

<div id="table-6" class="table-responsive">
  <table class="table table-sm">
    <caption style="caption-side: top; color: var(--global-text-color);"><strong>Table 6.</strong> One set of independent gates trained jointly on all eight tasks, compared with gates trained separately on each task and the base model. Held-out scores are averaged equally across tasks.</caption>
    <thead>
      <tr><th scope="col">Qwen3 Base size</th><th scope="col">Base model</th><th scope="col">One shared gate set</th><th scope="col">Task-specific gates</th><th scope="col">Shared − task-specific</th></tr>
    </thead>
    <tbody>
      <tr><th scope="row">0.6B</th><td>45.92</td><td>73.51</td><td>74.39</td><td>−0.88</td></tr>
      <tr><th scope="row">1.7B</th><td>54.28</td><td>75.58</td><td>76.90</td><td>−1.32</td></tr>
      <tr><th scope="row">4B</th><td>58.96</td><td>77.52</td><td>79.97</td><td>−2.45</td></tr>
    </tbody>
  </table>
</div>

To determine this, I evaluated these checkpoints on three benchmarks with tasks outside the training mix: ARC-Easy, HellaSwag, and WinoGrande. ARC-Easy <a href="#clark2018arc"><d-cite key="clark2018arc"></d-cite></a> asks the model to answer multiple-choice grade-school science questions. HellaSwag <a href="#zellers2019hellaswag"><d-cite key="zellers2019hellaswag"></d-cite></a> asks it to choose the most plausible continuation of an everyday situation. WinoGrande <a href="#sakaguchi2020winogrande"><d-cite key="sakaguchi2020winogrande"></d-cite></a> asks it to fill in a blank with one of two nouns, using context and common sense to decide which one fits. [Table 7](#table-7) shows how the shared gates performed relative to the base model. Of the three benchmarks, ARC-Easy is closest to the factual question-answering tasks in the training mix. It was also the only benchmark to improve relative to the base model, although the improvement diminished with model size, from 4.3 points at 0.6B to 3.6 at 1.7B and 1.9 at 4B. The shared gates hurt performance on HellaSwag and WinoGrande at all three sizes. It is clear that performance benefits do not extend reliably to benchmarks outside the training mix.



<div id="table-7" class="table-responsive">
  <table class="table table-sm">
    <caption style="caption-side: top; color: var(--global-text-color);"><strong>Table 7.</strong> Accuracy change from the base model, in percentage points, after applying the shared gates to benchmarks outside the eight-task training mix.</caption>
    <thead>
      <tr><th scope="col">Benchmark</th><th scope="col">0.6B</th><th scope="col">1.7B</th><th scope="col">4B</th></tr>
    </thead>
    <tbody>
      <tr><th scope="row">ARC-Easy</th><td>+4.34</td><td>+3.62</td><td>+1.94</td></tr>
      <tr><th scope="row">HellaSwag</th><td>−10.48</td><td>−13.10</td><td>−10.32</td></tr>
      <tr><th scope="row">WinoGrande</th><td>−4.10</td><td>−6.08</td><td>−8.84</td></tr>
    </tbody>
  </table>
</div>


### At the same compute budget, which method performs the best?
In the main experiment, I gave each method the same training limit, with early stopping. But one update can cost more for one method than for another. That raises a different question: which method gets the best score for the same amount of computation? To explore this, I consider Qwen3-0.6B Base and the FEVER dataset. I compare independent gates, rank-1 LoRA, rank-8 LoRA, full fine-tuning, and LASER. In [Table 8](#table-8), I report the cost of a single training step for the four gradient-based methods and the cost of one search candidate for LASER. For a training step, I calculate the FLOPs from the matrix dimensions in the forward and backward passes and add the cost of the Adam update. For a LASER candidate, I count the work to construct one reduced-rank matrix and score the edited model on all ~2,600 FEVER validation examples. I train each of the four gradient-based methods for 200 optimizer updates without early stopping. I evaluate every 10 steps through step 100, then every 25 steps through step 200. LASER is scored after each of the 588 candidates it tests. I conduct LASER's search starting from the last MLP block and move towards the front of the model, consistent with the original paper <a href="#sharma2024laser"><d-cite key="sharma2024laser"></d-cite></a>. For the training runs, I count only the FLOPs spent on training updates, omitting evaluation. For LASER, I also count evaluation because it is how the search decides which edits to keep.


<div id="table-8" class="table-responsive">
  <table class="table table-sm">
    <caption style="caption-side: top; color: var(--global-text-color);"><strong>Table 8.</strong> Compute for one training update or one LASER candidate on FEVER.</caption>
    <thead>
      <tr><th scope="col">Method</th><th scope="col">TFLOPs</th></tr>
    </thead>
    <tbody>
      <tr><th scope="rowgroup" colspan="2">One training update on the same batch</th></tr>
      <tr><th scope="row">Independent gates</th><td>12.74</td></tr>
      <tr><th scope="row">Rank-1 LoRA</th><td>11.07</td></tr>
      <tr><th scope="row">Rank-8 LoRA</th><td>11.14</td></tr>
      <tr><th scope="row">Full fine-tuning</th><td>16.72</td></tr>
    </tbody>
    <tbody>
      <tr><th scope="rowgroup" colspan="2">One search candidate on the full validation set</th></tr>
      <tr><th scope="row">Composed LASER</th><td>174.61</td></tr>
    </tbody>
  </table>
</div>

[Figure 7](#figure-7) shows the best validation accuracy each method reached as it spent more compute on training updates or LASER search. On FEVER, gradient-based methods substantially outperformed LASER. By step 20, independent gates reached 75.20% validation accuracy after 0.25 PFLOPs. The full LASER search reached 68.78% after 102.67 PFLOPs.
LoRA was more compute-efficient than the gates. At 1 PFLOP, both LoRA ranks were above 80% validation accuracy, while independent gates reached 78.95%. At the same 1 PFLOP budget, full fine-tuning reached 78.83%, nearly the same as the gates’ 78.95%. 


<div id="figure-7" class="row justify-content-center">
  <div class="col-sm-12">
    {% include figure.liquid path="assets/img/2026-12-15-sdk9751-spectral-gates/fever-compute.png" class="img-fluid" alt="FEVER validation accuracy against cumulative compute for independent gates, two LoRA ranks, full fine-tuning, and composed LASER" %}
    <div class="caption" style="color: var(--global-text-color);"><strong>Figure 7.</strong> FEVER validation accuracy versus cumulative training or search FLOPs on Qwen3-0.6B Base. Dots show individual checkpoints or LASER candidates, and each line shows the best score reached so far.</div>
  </div>
</div>


### At the same parameter count, which method performs better?
In my main experiment, I found that rank-1 LoRA generally outperforms independent gates. However, LoRA has significantly more trainable parameters than our approach (recall [Table 2](#table-2)). To study this, I compare the two methods on the FEVER dataset with Qwen3-0.6B Base, giving each 86,016 trainable parameters. Independent gates use that budget across all 84 MLP projections. Rank-1 LoRA uses 4,096 parameters per projection, so I apply it to 21 MLP projections. To account for sensitivity to the choice of projections, I repeat the experiment with three randomly selected sets of 21 projections. I use the same early-stopping rule for both methods. I select the checkpoint with the best validation score and evaluate it on a held-out set of data.

[Table 9](#table-9) shows the matched-parameter results alongside the rank-1 LoRA result from the main experiment.

<div id="table-9" class="table-responsive">
  <table class="table table-sm">
    <caption style="caption-side: top; color: var(--global-text-color);"><strong>Table 9.</strong> FEVER accuracy for independent gates and rank-1 LoRA. The entry for 21 projections is the mean ± sample standard deviation across three random placements.</caption>
    <thead>
      <tr><th scope="col">Method</th><th scope="col">Trainable parameters</th><th scope="col">Validation accuracy (%)</th><th scope="col">Held-out accuracy (%)</th></tr>
    </thead>
    <tbody>
      <tr><th scope="row">Independent gates</th><td>86,016</td><td>79.06</td><td>78.51</td></tr>
      <tr><th scope="row">Rank-1 LoRA, 21 random projections</th><td>86,016</td><td>79.90 ± 0.83</td><td>79.19 ± 0.60</td></tr>
      <tr><th scope="row">Rank-1 LoRA, all 84 projections (main experiment)</th><td>344,064</td><td>81.80</td><td>81.11</td></tr>
    </tbody>
  </table>
</div>

At the same parameter count, the two methods were close. Rank-1 LoRA averaged 79.19% held-out accuracy, 0.68 percentage points above independent gates. Two of the three random placements scored slightly higher than the gates, and one tied. The full-coverage LoRA run from the main experiment scored 81.11% with four times as many trainable parameters. With more compute, I would repeat this comparison on more tasks and model sizes to see whether the two methods perform similarly when given the same number of trainable parameters.


### How much does the model forget?
So far, I’ve looked at what the model gains from fitting gates to a task. What does it forget? Biderman et al. <a href="#biderman2024lora"><d-cite key="biderman2024lora"></d-cite></a> found that LoRA preserved more of the base model’s performance on other tasks than full fine-tuning did. I use rank-1 LoRA as a comparison and ask how much each method changes the model’s ability to predict ordinary web text. For each training task, I take the selected independent-gate and rank-1 LoRA checkpoints and measure their next-token loss on the same 2,048 FineWeb <a href="#penedo2024fineweb"><d-cite key="penedo2024fineweb"></d-cite></a> documents, totaling approximately 1.43 million tokens. I compare each checkpoint with the base model of the same size. An increase in loss means the adapted model predicts that web text less accurately.

[Table 10](#table-10) shows how much FineWeb loss changed for each training task. Both methods increased FineWeb loss in all 24 task–size comparisons. However, independent gates consistently led to more forgetting than rank-1 LoRA. At each model size, the average increase in loss was more than twice as large for independent gates as for LoRA. Interestingly, the average increase in loss decreased with model size for both methods.

<div id="table-10" class="table-responsive">
  <table class="table table-sm">
    <caption style="caption-side: top; color: var(--global-text-color);"><strong>Table 10.</strong> Change in FineWeb next-token loss from the same-size base model, in nats per token. Higher values mean worse prediction.</caption>
    <colgroup span="1"></colgroup>
    <colgroup span="2"></colgroup>
    <colgroup span="2"></colgroup>
    <colgroup span="2"></colgroup>
    <thead>
      <tr><th scope="col" rowspan="2">Training task</th><th scope="colgroup" colspan="2">0.6B</th><th scope="colgroup" colspan="2">1.7B</th><th scope="colgroup" colspan="2">4B</th></tr>
      <tr><th scope="col">Gates</th><th scope="col">Rank-1 LoRA</th><th scope="col">Gates</th><th scope="col">Rank-1 LoRA</th><th scope="col">Gates</th><th scope="col">Rank-1 LoRA</th></tr>
    </thead>
    <tbody>
      <tr><th scope="row">CounterFact</th><td>+2.148</td><td>+1.425</td><td>+1.998</td><td>+1.384</td><td>+1.727</td><td>+1.289</td></tr>
      <tr><th scope="row">HotpotQA</th><td>+0.140</td><td>+0.029</td><td>+0.125</td><td>+0.052</td><td>+0.079</td><td>+0.015</td></tr>
      <tr><th scope="row">FEVER</th><td>+0.235</td><td>+0.015</td><td>+0.132</td><td>+0.007</td><td>+0.080</td><td>+0.006</td></tr>
      <tr><th scope="row">Bios Gender</th><td>+0.475</td><td>+0.022</td><td>+0.236</td><td>+0.017</td><td>+0.339</td><td>+0.014</td></tr>
      <tr><th scope="row">Bios Profession</th><td>+0.710</td><td>+0.074</td><td>+0.709</td><td>+0.045</td><td>+0.525</td><td>+0.050</td></tr>
      <tr><th scope="row">Epistemic Reasoning</th><td>+0.069</td><td>+0.003</td><td>+0.047</td><td>+0.001</td><td>+0.038</td><td>+0.0003</td></tr>
      <tr><th scope="row">WikidataQA</th><td>+0.719</td><td>+0.364</td><td>+0.714</td><td>+0.316</td><td>+0.860</td><td>+0.316</td></tr>
      <tr><th scope="row">TruthfulQA</th><td>+0.250</td><td>+0.007</td><td>+0.353</td><td>+0.005</td><td>+0.146</td><td>+0.013</td></tr>
    </tbody>
    <tfoot style="border-top: 2px solid var(--global-text-color); font-weight: bold;">
      <tr><th scope="row">Average across all eight tasks</th><td>+0.594</td><td>+0.242</td><td>+0.539</td><td>+0.228</td><td>+0.474</td><td>+0.213</td></tr>
    </tfoot>
  </table>
</div>



One possible explanation is how each method changes a weight matrix. Rank-1 LoRA adds an update along a single output direction per projection. Independent gates, on the other hand, can simultaneously attenuate many of the matrix’s original singular directions. As we saw in [Figure 5](#figure-5), this attenuation occurs across the entire singular-value spectrum. Some of these directions may also be important for predicting ordinary text.

While independent gates achieve nearly the same task performance as rank-1 LoRA with substantially fewer trainable parameters, they appear to do so at a greater cost to the model’s general language modeling ability.

## Related Work

Sun et al. propose a similar mechanism in Transformer², which they call *singular-value fine-tuning* <a href="#sun2025transformer"><d-cite key="sun2025transformer"></d-cite></a>. They use reinforcement learning to train task-specific singular value gates, then select or combine them at inference time to adapt to new tasks. I train gates with supervised answer-token loss to ask which parts of LASER’s cutoff matter. I compare a smooth cutoff with independent gates to see which components are weakened, whether the resulting edits transfer, and how they affect the model’s ability to predict ordinary text.

Lu et al. propose *Deletion Tuning* <a href="#lu2026deletion"><d-cite key="lu2026deletion"></d-cite></a>, which learns which individual weights in each MLP gate projection to keep or set to zero. My gates instead act on singular components, so a single gate can weaken an entire direction in a weight matrix. Lu et al. found that their binary masks preserved prior-task accuracy during reinforcement learning. In my supervised experiments, spectral attenuation increased FineWeb loss more than rank-1 LoRA. These results raise the question of whether what we remove matters as much as how much we remove.

## Limitations

My largest constraint was total compute. This led to the following limitations:
1. I trained most configurations once. More compute would be required to establish performance across training seeds.
2. I considered only one model family, Qwen3 Base, and only models with up to 4B parameters. Repeating the experiments with more model families and larger checkpoints would show how stable these patterns are. 
3. Finally, I compared methods at matched parameter and compute budgets on FEVER with Qwen3-0.6B Base. Extending these experiments to more datasets and larger models would help confirm these results.

## Conclusion
To conclude, I return to the questions I asked in the introduction.

First, can we find effective LASER-like interventions through gradient descent? Both proposed gating mechanisms improved average performance across all three model sizes, with the smooth cutoff requiring as few as 84 trainable parameters.

Second, is it necessary to attenuate singular values in order of their magnitude? Independent gates outperformed the smooth cutoff in all 24 task–size comparisons. Interestingly, these gates learned to attenuate singular directions across the entire spectrum.

Finally, can gradient descent find effective interventions with less compute than LASER’s explicit search? Independent gates surpassed LASER’s best validation score using less than 1% of the compute of the full search.

Perhaps the most interesting finding is that simply attenuating existing singular directions recovered 96.4% of the average performance improvement achieved by rank-1 LoRA, despite requiring substantially fewer trainable parameters. However, this came at the expense of greater forgetting, and improvements did not reliably generalize to other tasks.


## AI Disclosure
I used OpenAI Codex as a research assistant for this project. It helped me brainstorm and refine experiments, write and debug code, coordinate training and evaluation runs, check results against experiment logs, and create figures and tables. For this post, I used it to help find related work, organize the results, and suggest and revise wording. I directed the project, made the final decisions about what to report and how to interpret it, and take responsibility for the report’s accuracy.

## Appendix

### Transfer heatmaps

Rows show the task used for training, and columns show the task used for evaluation. Each cell shows the score change relative to the matching base-model evaluation. All panels use the same color scale. The outlined diagonal shows same-task performance and is excluded from Figure 6.

<div id="figure-a1">
  {% include figure.liquid path="assets/img/2026-12-15-sdk9751-spectral-gates/transfer-heatmaps-0p6b.png" class="img-fluid" alt="Task-by-task transfer heatmaps for three methods at 0.6B" %}
  <div class="caption" style="color: var(--global-text-color);"><strong>Figure A1.</strong> Transfer at 0.6B.</div>
</div>

<div id="figure-a2">
  {% include figure.liquid path="assets/img/2026-12-15-sdk9751-spectral-gates/transfer-heatmaps-1p7b.png" class="img-fluid" alt="Task-by-task transfer heatmaps for three methods at 1.7B" %}
  <div class="caption" style="color: var(--global-text-color);"><strong>Figure A2.</strong> Transfer at 1.7B.</div>
</div>

<div id="figure-a3">
  {% include figure.liquid path="assets/img/2026-12-15-sdk9751-spectral-gates/transfer-heatmaps-4b.png" class="img-fluid" alt="Task-by-task transfer heatmaps for three methods at 4B" %}
  <div class="caption" style="color: var(--global-text-color);"><strong>Figure A3.</strong> Transfer at 4B.</div>
</div>

### Shared and task-specific gates

<div id="figure-a4">
  {% include figure.liquid path="assets/img/2026-12-15-sdk9751-spectral-gates/joint-by-task.png" class="img-fluid" alt="Shared and task-specific gates score similarly on Bios Gender and Epistemic Reasoning. The largest gap is on HotpotQA at 4B, where shared gates trail by 6.08 points." %}
  <div class="caption" style="color: var(--global-text-color);"><strong>Figure A4.</strong> Held-out scores for gates trained on all eight tasks and gates trained on each task separately. The gap is the shared score minus the task-specific score in percentage points.</div>
</div>
