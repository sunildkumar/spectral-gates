# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib==3.10.6"]
# ///
"""Draw an illustrative differentiable cutoff; no model data or experiments.

From the repository root:
UV_CACHE_DIR=.build/uv-cache MPLCONFIGDIR=.build/matplotlib uv run --script \
    science-dl/final-project/figures/plot_spectral_cutoff.py
"""

from math import exp
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    # Indices increase from largest to smallest original singular value.
    r, cutoff, temperature = 32, 16.5, 1.5
    indices = list(range(1, r + 1))
    sigmoid_gate = lambda i: 1 / (1 + exp((i - cutoff) / temperature))
    x = [1 + (r - 1) * j / 600 for j in range(601)]
    color = "#245da8"
    with plt.rc_context({"font.size": 11, "svg.fonttype": "none", "svg.hashsalt": "spectral-cutoff"}):
        fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
        fig.set_facecolor("white")
        ax.set_facecolor("white")
        ax.plot(x, [sigmoid_gate(i) for i in x], color=color, linewidth=2.6)
        ax.scatter(indices, [sigmoid_gate(i) for i in indices], s=18, color=color, zorder=3)
        ax.plot([cutoff, cutoff], [0, 1.08], color="0.6", linewidth=1, linestyle="--")
        ax.scatter([cutoff], [0.5], s=40, facecolor="white", edgecolor=color, zorder=4)
        ax.annotate("Cutoff c\nGate = 0.5", xy=(cutoff, 0.5), xytext=(21, 0.61),
                    arrowprops={"arrowstyle": "->", "color": "0.4"}, color="0.2")
        regions = [
            ("Mostly retained", "$g_i \\approx 1$", (5, sigmoid_gate(5)), (5.5, 1.20)),
            ("Partially retained", "$0 < g_i < 1$", (15, sigmoid_gate(15)), (16.5, 1.20)),
            ("Mostly suppressed", "$g_i \\approx 0$", (28, sigmoid_gate(28)), (27.5, 1.20)),
        ]
        for title, detail, point, label in regions:
            ax.annotate(title + "\n" + detail, xy=point, xytext=label,
                        ha="center", va="bottom", color="0.15",
                        arrowprops={"arrowstyle": "->", "color": "0.55", "lw": 1})
        ax.set(xlim=(0, r + 1), ylim=(-0.06, 1.43),
               xlabel="Singular component index i (largest singular value first)",
               ylabel="Retained fraction $g_i$")
        ax.set_xticks([1, 8, 16, 24, 32])
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("0.65")
        ax.tick_params(colors="0.25")
        ax.set_title("Learned spectral cutoff", loc="left", pad=16, weight="medium")
        out = Path(__file__).resolve().parent
        for extension in ("png", "svg"):
            path = out / f"spectral_cutoff.{extension}"
            metadata = {"Date": None} if extension == "svg" else None
            fig.savefig(path, dpi=200, facecolor="white", metadata=metadata)
            if extension == "svg":
                path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
            print(path)
        plt.close(fig)


if __name__ == "__main__":
    main()
