"""Plot per-building Row-F1 against published BuildingQA systems (blog/figures/buildingqa_baselines.png).

Published numbers are Row Matching F1 from BrickQA (Ko et al., BuildSys 2026), Table 2, all with
Gemini 2.5 Flash; their question-weighted Brick-3 means (30/36/76 questions) reproduce the
0.428 / 0.510 / 0.597 reported in its Fig. 4. BrickTrace numbers are Row Matching F1 with Gemini 2.5 Pro
from the BrickTrace paper, Table 2; their question-weighted mean reproduces its 0.384.
BRIDGE numbers are the Skeleton + GNN context (config E9) with Gemini 2.5 Flash, mean of 3 runs.

Usage: python blog/code/figures/plot_baselines.py [results/rowf1_per_run.csv] [blog/figures/buildingqa_baselines.png]
"""
import sys

import matplotlib.pyplot as plt
import pandas as pd

SRC = sys.argv[1] if len(sys.argv) > 1 else "results/rowf1_per_run.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "blog/figures/buildingqa_baselines.png"

PANELS = [  # (column, title)
    ("DFLEX", "DFLEX\n36 questions, 629 triples"),
    ("TUC", "TUC\n30 questions, 1,855 triples"),
    ("BLDG11", "BLDG11\n76 questions, 62,578 triples"),
    ("Brick-3", "All three\n142 questions, question-weighted"),
]
PUBLISHED = {  # system -> {building: Row-F1}
    "ReAct-5000T": {"DFLEX": 0.593, "TUC": 0.710, "BLDG11": 0.238, "Brick-3": 0.428},
    "BrickQA-100T": {"DFLEX": 0.472, "TUC": 0.933, "BLDG11": 0.361, "Brick-3": 0.510},
    "BrickQA-5000T": {"DFLEX": 0.676, "TUC": 0.989, "BLDG11": 0.405, "Brick-3": 0.597},
    "BrickTrace (2.5 Pro)": {"DFLEX": 0.528, "TUC": 0.500, "BLDG11": 0.270, "Brick-3": 0.384},
}
OURS = "BRIDGE"
BLUE, GREY, INK, MUTED, GRID = "#2b74d9", "#c9c6bc", "#1f1f1f", "#6b6b6b", "#e4e4e4"

df = pd.read_csv(SRC)
ours = df[(df.llm == "gemini-2.5-flash") & (df.config == "E9")][[c for c, _ in PANELS]].mean()
rows = {**PUBLISHED, OURS: ours.to_dict()}
systems = list(rows)[::-1]  # first system at the top

plt.rcParams["font.family"] = ["Segoe UI", "Arial", "sans-serif"]
fig, axes = plt.subplots(1, len(PANELS), figsize=(13, 3.6), dpi=150, sharey=True)
fig.subplots_adjust(left=0.135, right=0.985, top=0.83, bottom=0.09, wspace=0.12)

for ax, (col, title) in zip(axes, PANELS):
    for y, name in enumerate(systems):
        v = rows[name].get(col)
        if v is None:
            ax.text(0.02, y, "–", va="center", fontsize=11, color=MUTED)
            continue
        ax.barh(y, v, height=0.62, color=BLUE if name == OURS else GREY, zorder=2)
        ax.text(v + 0.02, y, f"{v:.3f}", va="center", fontsize=10,
                color=INK, fontweight="bold" if name == OURS else "normal")
    ax.set_title(title, fontsize=11, color=INK, loc="left", linespacing=1.5)
    ax.set_xlim(0, 1.18)
    ax.set_xticks([0, 0.5, 1.0])
    ax.tick_params(axis="x", labelsize=9.5, colors=MUTED, length=0)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)

axes[0].set_yticks(range(len(systems)), systems, fontsize=11, color=INK)
for lbl in axes[0].get_yticklabels():
    if lbl.get_text() == OURS:
        lbl.set_fontweight("bold")

fig.savefig(OUT, facecolor="white")
print("wrote", OUT)
