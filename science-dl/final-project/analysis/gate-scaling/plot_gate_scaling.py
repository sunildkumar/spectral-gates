# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib==3.10.6"]
# ///
"""Recompute counts and figures offline from the saved official configurations."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter


ROOT = Path(__file__).resolve().parent


def count(snapshot):
    c = snapshot["config"]
    d, layers, h = c["hidden_size"], c["num_hidden_layers"], c["head_dim"]
    q = c["num_attention_heads"] * h
    kv = c["num_key_value_heads"] * h
    assert c["attention_bias"] is False
    moe = c["model_type"] == "qwen3_moe"
    if moe:
        assert c["decoder_sparse_step"] == 1 and c["mlp_only_layers"] == []
    experts = c["num_experts"] if moe else 1
    m = c["moe_intermediate_size"] if moe else c["intermediate_size"]

    # Separate SVDs for q, k, v, o, and each gate/up/down MLP weight.
    shapes = {
        "q_proj": (q, d), "k_proj": (kv, d),
        "v_proj": (kv, d), "o_proj": (d, q),
        "gate_proj": (m, d), "up_proj": (m, d), "down_proj": (d, m),
    }
    attn = sum(min(shapes[n]) for n in ("q_proj", "k_proj", "v_proj", "o_proj"))
    mlp = experts * sum(min(shapes[n]) for n in ("gate_proj", "up_proj", "down_proj"))

    # Independent audit of the total parameter count (including ungated weights).
    # Per block: projection weights, optional MoE router, two residual RMSNorms,
    # and Q/K RMSNorms whose vectors each have length head_dim.
    attn_weights = sum(a * b for a, b in list(shapes.values())[:4])
    mlp_weights = experts * sum(a * b for a, b in list(shapes.values())[4:])
    router_weights = experts * d if moe else 0
    norm_weights = 2 * d + 2 * h
    embedding_weights = c["vocab_size"] * d * (1 if c["tie_word_embeddings"] else 2)
    base = embedding_weights + d + layers * (
        attn_weights + mlp_weights + router_weights + norm_weights
    )
    assert base == snapshot["safetensors"]["total"], snapshot["repo_id"]
    total = layers * (attn + mlp)
    return {
        "size": snapshot["repo_id"].split("Qwen3-")[1].removesuffix("-Base"),
        "architecture": "MoE" if moe else "Dense",
        "public_base_checkpoint": snapshot["public_base_checkpoint"],
        "model_parameters": base,
        "attention_gates": layers * attn,
        "mlp_gates": layers * mlp,
        "total_gates": total,
        "gate_percent": 100 * total / base,
        "layers": layers, "hidden_size": d, "query_width": q, "kv_width": kv,
        "mlp_width_per_expert": m, "experts_per_layer": experts,
        "repo_id": snapshot["repo_id"], "revision": snapshot["revision"],
        "config_url": snapshot["config_url"],
    }


def main():
    rows = sorted(
        (count(json.loads(p.read_text())) for p in (ROOT / "configs").glob("*.json")),
        key=lambda r: r["model_parameters"],
    )
    assert len(rows) == 8
    assert next(r for r in rows if r["size"] == "0.6B")["total_gates"] == 200704
    with (ROOT / "gate_counts.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "svg.fonttype": "none", "svg.hashsalt": "qwen3-gate-scaling",
        "savefig.facecolor": "white",
    })
    fig, ax = plt.subplots(figsize=(11.8, 7.9))
    fig.subplots_adjust(left=0.10, right=0.96, bottom=0.31, top=0.80)
    colors = {"Dense": "#2463A8", "MoE": "#C55A11"}
    dense = [r for r in rows if r["architecture"] == "Dense"]
    public_dense = [r for r in dense if r["public_base_checkpoint"]]
    ax.plot([r["model_parameters"] / 1e9 for r in public_dense],
            [r["total_gates"] / 1e6 for r in public_dense],
            color=colors["Dense"], lw=1.7, alpha=0.65, zorder=2)
    ax.plot([dense[-2]["model_parameters"] / 1e9, dense[-1]["model_parameters"] / 1e9],
            [dense[-2]["total_gates"] / 1e6, dense[-1]["total_gates"] / 1e6],
            color=colors["Dense"], lw=1.4, ls="--", alpha=0.6, zorder=2)
    offsets = {
        "0.6B": (9, 12), "1.7B": (9, 12), "4B": (-12, 17),
        "8B": (9, -28), "14B": (9, 11), "32B": (9, 12),
        "30B-A3B": (-12, 15), "235B-A22B": (-12, -32),
    }
    for row in rows:
        x, y = row["model_parameters"] / 1e9, row["total_gates"] / 1e6
        color = colors[row["architecture"]]
        ax.scatter(x, y, s=90, marker="o" if row["architecture"] == "Dense" else "D",
                   facecolors=color if row["public_base_checkpoint"] else "white",
                   edgecolors=color, linewidths=1.9, zorder=3)
        dx, dy = offsets[row["size"]]
        gates = f"{y:.3f}M" if y < 10 else f"{y:.2f}M"
        ax.annotate(f"{row['size']}\n{gates} gates", (x, y), xytext=(dx, dy),
                    textcoords="offset points", ha="left" if dx > 0 else "right",
                    va="bottom" if dy > 0 else "top", fontsize=10, color=color,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1.5})
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.45, 340)
    ax.set_ylim(0.14, 100)
    ax.set_xticks([0.6, 1, 2, 4, 8, 16, 32, 64, 128, 235])
    ax.set_yticks([0.2, 0.5, 1, 2, 5, 10, 20, 50])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(which="major", color="#DEE4EB", lw=0.7)
    ax.set_axisbelow(True)
    ax.set_xlabel("Model parameters (billions; total, including embeddings) · log scale", labelpad=13)
    ax.set_ylabel("Trainable spectral gate parameters (millions) · log scale", labelpad=13)
    legend = [
        Line2D([], [], color=colors["Dense"], marker="o", lw=1.5, label="Dense"),
        Line2D([], [], color=colors["MoE"], marker="D", lw=0, label="Mixture of experts"),
        Line2D([], [], color="#555555", marker="o", markerfacecolor="white", lw=0,
               label="Architecture only; Base checkpoint not verified"),
    ]
    ax.legend(handles=legend, loc="upper left", frameon=False, fontsize=10)
    fig.text(0.10, 0.94, "How many gates does a Qwen3 model need?",
             fontsize=23, weight="bold", ha="left")
    fig.text(0.10, 0.89, "One weight per singular component of every attention and MLP projection",
             fontsize=12, color="#38485A", ha="left")
    fig.text(0.10, 0.845, "Dense: 0.201M–1.769M gates     |     MoE: 14.40M–56.31M gates across all experts",
             fontsize=11, color="#38485A", ha="left")
    fig.text(0.10, 0.12,
             "Coverage: q/k/v/o + MLP gate/up/down in every block; separate SVD per expert matrix.\n"
             "Embeddings, output head, normalization weights, and MoE routers are not gated.\n"
             "32B and 235B use post-trained architecture configs; filled markers use public Base checkpoints.",
             fontsize=9.5, linespacing=1.65, color="#4F5C6A", ha="left")
    fig.text(0.10, 0.045,
             "Sources: official Qwen configurations + Hugging Face Safetensors metadata · Retrieved 2026-10-23\n"
             "Counts are analytical; no model weights were downloaded. Gate count does not measure training memory or compute.",
             fontsize=8.7, linespacing=1.6, color="#697584", ha="left")
    fig.savefig(ROOT / "qwen3_gate_scaling.png", dpi=180)
    svg = ROOT / "qwen3_gate_scaling.svg"
    fig.savefig(svg, metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)
    for row in rows:
        print(f"{row['size']:>12}: {row['model_parameters']:>15,} model params; "
              f"{row['total_gates']:>12,} gates ({row['gate_percent']:.5f}%)")


if __name__ == "__main__":
    main()
