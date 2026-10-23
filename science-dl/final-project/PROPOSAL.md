# Science of Deep Learning Final Project Proposal

<!-- Final submission: 1–2 PDF pages maximum. Draft in Markdown; typeset in LaTeX after the content is complete. -->
Name: Sunil Kumar
Date: October 23rd, 2026

## 1. The research question or application you plan to explore

LASER (cite LASER) proposes a strategy to replace selected weight matrices in an LLM with their low-rank approximation. The authors perform a  search over matrix type, layer, and retained rank to find an approximation that improves model performance on a task-specific validation dataset. They propose that one can compose multiple LASER operations via a greedy search, sequentially choosing an intervention that improves performance.

Subsequent work (cite Compress to Impress) uses gradients of the singular values of a weight matrix measured when computing the loss on a small task-specific dataset. This allows them to identify promising matrices for LASER. Additionally, they adopt an approach referred to as "block splitting", which splits a given weight matrix into 2 or more consecutive row blocks, performing independent SVD followed by rank truncation within each block. This approach expands the candidate set to include more possible interventions. According to the authors, this approach also improves SVD's ability to separate signal from noise and produce a rank truncation that improves downstream performance. Overall, this work showed that task-specific LASER interventions can be identified much faster than with the original search procedure while generally maintaining comparable downstream accuracy.

Together, these studies demonstrate that selective rank reduction can improve downstream performance, but leave open whether such interventions can be learned directly and what the learned interventions might reveal. Rather than selecting one LASER operation at a time through search, I would like to investigate whether iterative gradient-based optimization can jointly learn spectral interventions across multiple weight matrices that outperform previous approaches.. Additionally, I would like to understand whether different singular components are useful for particular tasks.

## 2. Your proposed methodology, including a concise overview of the deep learning methods you intend to use



## 3. Potential evaluation metrics for assessing the success of your project


## AI Disclosure
I worked with ~2 different OpenAI Codex agents which acted as research assistants when writing this proposal. I would approximate that >90% of the words above were written by me, but I used these tools to help identify places where I was imprecise or inconsistent with the literature and assist in improving clarity.

Additionally, I used one of these agents to typeset my draft that was originally written in markdown to LaTeX.

## Works Cited
1. Laser (Replace with proper citation)
2. Compress to impress (Replace with proper citation)
