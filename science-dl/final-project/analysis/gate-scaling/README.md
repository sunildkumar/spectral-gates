# Qwen3 spectral gate parameter scaling

Requested calculation, October 23, 2026. The owner selected the Qwen3 Base family
for comparison across sizes, rather than the newer hybrid/multimodal Qwen3.8
architectures. This is an architectural calculation, not an experiment or a
model-selection decision.

- [Graph (PNG)](qwen3_gate_scaling.png)
- [Graph (editable SVG)](qwen3_gate_scaling.svg)
- [Exact counts and source revisions (CSV)](gate_counts.csv)
- [Offline calculation and plotting script](plot_gate_scaling.py)
- [Official configuration and parameter-metadata snapshots](configs/)

## Coverage and formula

Each selected weight matrix has its own fixed SVD and one independent scalar
gate per reduced-SVD component. A matrix with shape `out_features × in_features`
contributes `min(out_features, in_features)` gates. There is no tying across
heads, matrices, layers, or experts.

For every transformer block, count all four attention projections (`q_proj`,
`k_proj`, `v_proj`, `o_proj`) and all three gated-MLP projections (`gate_proj`,
`up_proj`, `down_proj`). In MoE blocks, count these three MLP projections for
**every expert**, whether or not it is activated for a particular token.

Embeddings, the vocabulary output head, normalization parameters, and the MoE
router are frozen and not gated. Model parameters on the x-axis include those
weights, count tied embeddings only once, and count all MoE experts. The x-axis
is total parameter count, not active parameters per token or the rounded size
in the model name. The routing network's existing gates and the MLP's existing
`gate_proj` are distinct from the added spectral gates.

Let `L` be layer count, `d` hidden width, `a = num_attention_heads * head_dim`,
`b = num_key_value_heads * head_dim`, and `m` the MLP intermediate width. For a
dense model:

```text
G_attention = L * [2 min(d, a) + 2 min(d, b)]
G_MLP       = L * 3 min(d, m)
G_total     = G_attention + G_MLP
```

For the two Qwen3 MoE architectures here, all blocks have `E` experts of width
`m_e`, with no separate shared expert:

```text
G_MLP       = L * E * 3 min(d, m_e)
G_total     = G_attention + G_MLP
```

These formulas use the actual head dimensions. In particular, do not assume
`num_attention_heads * head_dim == hidden_size` or that the key/value projections
have full hidden width. Likewise, MoE expert intermediate widths can be smaller
than hidden width. The script verifies these architectures against the saved
configurations before applying the formulas.

## Results

| Qwen3 size | Source checkpoint | Total model parameters | Attention gates | MLP gates | Total gates | Gates / model |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.6B | Base | 596,049,920 | 114,688 | 86,016 | 200,704 | 0.03367% |
| 1.7B | Base | 1,720,574,976 | 172,032 | 172,032 | 344,064 | 0.02000% |
| 4B | Base | 4,022,468,096 | 258,048 | 276,480 | 534,528 | 0.01329% |
| 8B | Base | 8,190,735,360 | 368,640 | 442,368 | 811,008 | 0.00990% |
| 14B | Base | 14,768,307,200 | 491,520 | 614,400 | 1,105,920 | 0.00749% |
| 30B-A3B | Base; MoE | 30,532,122,624 | 245,760 | 14,155,776 | 14,401,536 | 0.04717% |
| 32B | Architecture reference only | 32,762,123,264 | 786,432 | 983,040 | 1,769,472 | 0.00540% |
| 235B-A22B | Architecture reference only; MoE | 235,093,634,560 | 866,304 | 55,443,456 | 56,309,760 | 0.02395% |

Filled markers represent the six official Base checkpoints verified as public
at retrieval. Public `Qwen3-32B-Base` and `Qwen3-235B-A22B-Base` checkpoints were
not verified: those repository requests returned HTTP 401. For these two sizes,
the graph uses the public post-trained `Qwen3-32B` and `Qwen3-235B-A22B`
configurations and marks them with hollow symbols. Their counts describe those
released architectures; they do not establish the availability of pretrained
weights or experimentally verify equivalence to an unreleased base checkpoint.

Both graph axes are logarithmic so small models and large MoE models remain
readable together. Lines connect dense architecture sizes only as a visual guide;
no scaling law has been fitted. The MoE points are plotted separately because
replicating expert matrices changes the relationship between gate and model size.

## Interpretation

The dense models require about 0.20M to 1.77M gates. Their gate parameter fraction
declines across these sizes. Whole-model MoE coverage requires substantially more
gates: about 14.40M and 56.31M. The bottleneck dimension of each expert matrix
contributes independently, even when only eight experts are active per token.

Gate count is not a unique function of total model parameters: the number of
layers, matrix widths, grouped-query attention, embedding size, and expert count
all matter. For roughly comparable dense architectures, model matrix parameters
grow with products of widths while gate counts grow with bottleneck widths.
This explains why gate counts can grow more slowly than model size, without
establishing a universal exponent.

These counts describe one task's gate set. Keeping N independent task-specific
gate sets requires N times as many gate parameters. The frozen checkpoint and
SVD factors can in principle be shared between them. Counts exclude SVD storage,
activation memory, gradients, optimizer state, and the cost of decomposition or
backpropagation; a small gate count does not imply inexpensive model training.

## Sources and validation

The saved JSON snapshots contain each official `Qwen` repository ID, immutable
model revision, configuration URL, retrieval date, and Hugging Face Safetensors
parameter metadata. No model weights were downloaded.

- [Official Qwen3 model-family listing](https://github.com/QwenLM/Qwen3#qwen3-aka-qwen3-2504)
- [Qwen3 dense projection implementation, Transformers v4.51.3](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen3/modeling_qwen3.py)
- [Qwen3 MoE projection and expert implementation, Transformers v4.51.3](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py)

The script independently reconstructs total model parameter counts from the
configuration, including embeddings/output weights, residual and Q/K RMSNorms,
and MoE routing weights. Every reconstructed count must exactly match the
Hub's Safetensors total before a graph is written. It also checks the earlier
0.6B calculation of 200,704 gates. The CSV includes separate attention and MLP
totals, and all per-model configuration URLs. The PNG was visually inspected
after generation; the SVG is exported from the same Matplotlib figure.

Regenerate offline after uv has cached the declared plotting dependencies:

```sh
UV_CACHE_DIR=.build/uv-cache MPLCONFIGDIR=.build/matplotlib \
  uv run --script science-dl/final-project/analysis/gate-scaling/plot_gate_scaling.py
```

Run from the repository root. The script declares its pinned Matplotlib
dependency through uv script metadata and does not change project dependencies.
