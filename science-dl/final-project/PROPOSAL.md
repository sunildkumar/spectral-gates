# Science of Deep Learning Final Project Proposal

<!-- Final submission: 1–2 PDF pages maximum. Draft in Markdown; typeset in LaTeX after the content is complete. -->
Name: Sunil Kumar
Date: October 23rd, 2026

## 1. The research question or application you plan to explore

LASER (cite LASER) demonstrates that replacing selected LLM weight matrices with low-rank approximations can improve task-specific performance. Subsequent work (cite Compress to Impress) uses task-specific gradients to identify promising matrices and explores separate low-rank approximations of row blocks, substantially accelerating the search while generally maintaining comparable accuracy.

Together, these studies demonstrate that selective rank reduction can improve downstream performance, but leave open whether such interventions can be learned directly and what the learned interventions might reveal. Rather than selecting one LASER operation at a time through search, I would like to investigate whether iterative gradient-based optimization can jointly learn spectral interventions across multiple weight matrices that outperform previous approaches. Additionally, I would like to understand whether different singular components are useful for particular tasks.

## 2. Your proposed methodology, including a concise overview of the deep learning methods you intend to use
I propose that we add learnable gates to the MLP weight matrices within the Transformer blocks, following the focus of the original LASER paper's main experiments.

For each selected weight matrix $W$, compute a fixed singular value decomposition
$$
W=U\operatorname{diag}(s_1,\ldots,s_r)V^\top,
$$
where $s_i$ is the $i$th singular value, ordered as
$s_1\ge\cdots\ge s_r$, and $r$ is the number of singular components.

Let $g=(g_1,\ldots,g_r)$ be the gate vector, where $g_i\in(0,1)$
controls the fraction of component $i$ retained. The gated matrix is
$$
\widetilde W
=U\operatorname{diag}(s_1g_1,\ldots,s_rg_r)V^\top.
$$
We keep the singular values and singular vectors fixed and learn the gate parameters.
I have considered two gate formulations below. However, I'm not certain if either will work, or if one will perform better than the other.

1. **Learned spectral cutoff:** Each matrix has one learned parameter
   $b\in\mathbb{R}$, which determines a cutoff position $c$:
   $$
   c=(r+1)\sigma(b), \qquad
   g_i=\sigma\left(\frac{c-i}{T}\right).
   $$
   Here, $\sigma(x)$ is the sigmoid function and $T>0$
   is a fixed temperature controlling transition sharpness. Components
   before the cutoff are mostly retained, those after it are mostly
   suppressed, and those near it are partially retained. This provides a differentiable approximation to LASER’s hard rank cutoff,
   allowing the cutoff position to be learned through gradient-based optimization.

![Learned spectral cutoff showing mostly retained, partially retained, and mostly suppressed singular components.](figures/spectral_cutoff.png)

2. **Independent spectral gates:** Each singular component has its own
   learned parameter $a_i\in\mathbb{R}$:
   $$
   g_i=\sigma(a_i).
   $$
   This allows each component to be attenuated independently, without
   requiring a cutoff in singular-value order.

I intend on modifying an existing frozen language model with these gates and learning gate values through gradient descent with standard next-token loss. Should I find that the gates remain approximately open (e.g. all $g_i \approx 1$), I will consider adding L1 or L2 regularization of gate outputs $g_i$ to encourage attenuation. I would like to explore the impact of different training data, for example, by fitting the gates on a generic pre-training dataset like FineWeb (cite) versus something focused on specific topics like math or science.

In order to keep compute constraints reasonable, I plan on starting with the smallest possible model size. However, I would also like to examine how performance changes as a function of model size, so selecting a model family with pretrained models at different scales is also appealing. As a result, I think the Qwen3 family makes sense, which has dense models ranging from 0.6B to 32B parameters.

With the assistance of an AI agent, I estimate that training independent spectral gates with a microbatch size of 1 and 2,048-token sequences will require approximately 9–12 GiB of VRAM for Qwen3-0.6B and 85–95 GiB for Qwen3-32B. The cutoff formulation has fewer trainable parameters, although frozen model factors dominate memory in both cases. I have access to eight 24 GB RTX 3090/4090 GPUs and four 80 GB A100s, with distributed model sharding planned for larger experiments.

After training, I plan on evaluating both gate formulations on held-out data and comparing them to two baselines: (1) the base model and (2) LASER. If time permits, I will consider additional baselines like the greedy composition of LASER operations from (cite LASER) and the procedure described in (compress to impress cite). Additionally, I will inspect learned interventions, examining which layers and spectral positions are attenuated, and whether independent gates resemble a rank cutoff or learn a different pattern. If time permits, I will examine the impact of dataset choice on what gates learn and evaluate how dataset choice impacts downstream performance. Initially, I plan to evaluate on the same eight language-task settings used in LASER and Compress to Impress.

## 3. Potential evaluation metrics for assessing the success of your project
I will evaluate success using held-out task accuracy and cross-entropy loss, comparing both gate formulations with the base model and LASER. I will examine learned attenuation patterns across layers and singular components, including whether independent gates resemble rank cutoffs. I will also measure adaptation time to compare to (cite 1) and (cite 2). If time permits, I will evaluate cross-task transfer and repeat training across random seeds to assess variability. These analyses will establish whether learned gates improve performance and characterize their behavior even when they do not outperform LASER.


## AI Disclosure
I worked with ~2 different OpenAI Codex agents which acted as research assistants when writing this proposal. I would approximate that >90% of the words above were written by me, but I used these tools to help identify places where I was imprecise or inconsistent with the literature and assist in improving clarity. Additionally, the agents helped me make my formulations of the learnable gates mathematically precise and produce the diagram I present for the first proposed gating mechanism. Additionally, I used one of these agents to typeset this document, which was originally written in Markdown.

## Works Cited
1. Laser (Replace with proper citation)
2. Compress to impress (Replace with proper citation)
3. Fineweb
