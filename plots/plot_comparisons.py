"""Figure 1: every comparison on one axis, drawn from the stored RSA outputs.

  python -m plots.plot_comparisons --results results --out assets/comparisons.png
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["pdf.fonttype"] = 42

# row label, floor A output, floor B output (if a second floor was drawn)
ROWS = [
    ("H–M ({n})", "H-M", None),
    ("H–B ({n})", "H-B", "H-B_floorB"),
    ("M–B ({n})", "M-B", None),
    (r"M–B$_{{{n}}}$", "M-B_common", "M-B_common_floorB"),
]
RED, PINK, BLUE, GRAY = "#d62728", "#ff9896", "#1f77b4", "#bdbdbd"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="assets/comparisons.png")
    args = ap.parse_args()

    def read(name):
        with open(os.path.join(args.results, name + ".json")) as f:
            return json.load(f)

    fig, ax = plt.subplots(figsize=(4.9, 1.12))
    ys = list(range(len(ROWS)))[::-1]
    labels = []
    for y, (label, a, b) in zip(ys, ROWS):
        d = read(f"rsa_diff_{a}")
        labels.append(label.format(n=d["n_concepts"]))
        ax.plot([d["rho_floor"], d["rho_trained"]], [y, y], color=GRAY, lw=1.5, zorder=1)
        ax.scatter(d["rho_floor"], y, marker="^", s=40, color=RED, zorder=3)
        if b:
            ax.scatter(read(f"rsa_diff_{b}")["rho_floor"], y, marker="v", s=40, color=PINK, zorder=3)
        ax.scatter(d["rho_trained"], y, marker="o", s=40, color=BLUE, zorder=4)

    ceiling = read("rsa_ceiling_H")["rho"]
    ax.axvline(ceiling, color="0.35", ls="--", lw=1)
    ax.text(ceiling, len(ROWS) - 0.55, f"ceiling {ceiling:.3f}", ha="center", va="bottom",
            fontsize=7, color="0.3")
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlim(0.15, 1.0)
    ax.set_ylim(-0.4, len(ROWS) - 0.6)
    ax.set_xlabel(r"concept-space RSA  $\rho$", fontsize=8)
    ax.tick_params(axis="x", labelsize=7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    handles = [
        plt.Line2D([], [], marker="^", ls="", color=RED, label="floor A"),
        plt.Line2D([], [], marker="o", ls="", color=BLUE, label="trained"),
        plt.Line2D([], [], marker="v", ls="", color=PINK, label="floor B"),
    ]
    ax.legend(handles=handles, loc="center right", fontsize=7, frameon=False,
              bbox_to_anchor=(0.9, 0.5))
    fig.tight_layout(pad=0.3)
    fig.savefig(args.out, dpi=300)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
