"""Plot BuildingQA Row-F1 by LLM and context configuration (blog/figures/buildingqa_rowf1.png).

Usage: python blog/code/figures/plot_rowf1.py [results/rowf1_per_run.csv] [blog/figures/buildingqa_rowf1.png]
"""
import sys

import matplotlib.pyplot as plt
import pandas as pd

SRC = sys.argv[1] if len(sys.argv) > 1 else "results/rowf1_per_run.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "blog/figures/buildingqa_rowf1.png"
COL = "Brick-3"

NAMES = {
    "gemini-2.5-flash": "Gemini 2.5 Flash",
    "gemini-4-hydrogen": "Gemini 4 Hydrogen",
    "gpt-oss-120b": "GPT-OSS 120B",
    "nemotron-super-3": "Nemotron Super 3",
    "qwen-3.8-flash-next": "Qwen 3.8 Flash Next",
}
CONFIGS = [  # (config, legend label, color, marker size); one blue ramp, light to dark as context grows
    ("E0", "No context", "#84b9f3", 100),
    ("E1", "Text-kNN triples", "#519ced", 100),
    ("E5", "Skeleton", "#1b64be", 100),
    ("E9", "Skeleton + GNN", "#0e3d7e", 240),
]
INK, MUTED, GRID, TRACK = "#1f1f1f", "#6b6b6b", "#e4e4e4", "#e9e9e9"

df = pd.read_csv(SRC)
mean = df.groupby(["llm", "config"])[COL].mean().unstack()
mean = mean.sort_values("E9")  # best E9 at the top

plt.rcParams["font.family"] = ["Segoe UI", "Arial", "sans-serif"]
fig, ax = plt.subplots(figsize=(10, 4.8), dpi=150)
fig.subplots_adjust(left=0.2, right=0.95, top=0.86, bottom=0.13)

for y, (llm, row) in enumerate(mean.iterrows()):
    vals = row[[c for c, *_ in CONFIGS]]
    ax.plot([vals.min(), vals.max()], [y, y], color=TRACK, lw=7, solid_capstyle="round", zorder=1)
    for c, _, color, size in CONFIGS:
        # baselines drawn over E9, smaller, so a baseline that ties E9 shows inside its ring
        ax.scatter(row[c], y, s=size, color=color, edgecolor="white", linewidth=1.5, zorder=2 if c == "E9" else 3)
    ax.annotate(f"{row['E9']:.3f}", (row["E9"], y), xytext=(0, 11), textcoords="offset points",
                ha="center", va="bottom", fontsize=11, fontweight="bold", color=INK)

ax.set_yticks(range(len(mean)), [NAMES.get(m, m) for m in mean.index], fontsize=12, color=INK)
ax.set_ylim(-0.6, len(mean) - 0.3)
ax.set_xlim(0.25, 0.7)
ax.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7])
ax.tick_params(axis="x", labelsize=11, colors=MUTED, length=0)
ax.tick_params(axis="y", length=0, pad=10)
ax.grid(axis="x", color=GRID, lw=1)
ax.set_axisbelow(True)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xlabel("Row-F1 (3 Brick buildings)", fontsize=10.5, color=MUTED, loc="right")

handles = [plt.scatter([], [], s=size, color=color, edgecolor="white", linewidth=1.5) for _, _, color, size in CONFIGS]
fig.legend(handles, [label for _, label, *_ in CONFIGS], loc="upper center", bbox_to_anchor=(0.575, 0.995),
           ncol=4, frameon=False, fontsize=11, handletextpad=0.3, columnspacing=1.8, labelcolor=INK)

fig.savefig(OUT, facecolor="white")
print("wrote", OUT)
