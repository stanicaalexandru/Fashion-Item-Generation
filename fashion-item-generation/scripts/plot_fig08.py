"""Redraw figure 8 (FID-F vs. sampling time) from results/tables/table1_raw.csv.

The data are those written by the notebook. Only the label positions differ, so that labels do not overlap.
Usage: python scripts/plot_fig08.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent / "results"
X, Y = "Sampling (s / 1000 img)", "FID-F"
GAN_COLORS = {"DCGAN-tutorial": "#257de0", "DCGAN-tuned": "#f47230", "DCGAN-unstable": "#6a4ce2"}
GAN_LABEL_DY = {"DCGAN-tutorial": 8, "DCGAN-unstable": -13, "DCGAN-tuned": -3}
STEP_LABELS = {"10": (10, 2, "left"), "20": (10, 2, "left"), "50": (-9, -13, "right"), "100": (0, -17, "center"), "1000": (0, 10, "center")}

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbb",
                     "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True, "xtick.color": "#666",
                     "ytick.color": "#666", "axes.labelcolor": "#666", "axes.titlelocation": "left"})

df = pd.read_csv(ROOT / "tables" / "table1_raw.csv")
fig, ax = plt.subplots(figsize=(7.5, 4.2))

diffusion = df[df.Model.str.startswith("Diffusion")]
ax.plot(diffusion[X], diffusion[Y], color="#00b894", lw=2, marker="o", ms=7)
for _, row in diffusion.iterrows():
    label = row.Model.split(", ")[1]
    dx, dy, ha = STEP_LABELS[label.split()[1]]
    ax.annotate(label, (row[X], row[Y]), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=8.5)

for _, row in df[df.Model.str.startswith("DCGAN")].iterrows():
    ax.plot(row[X], row[Y], "o", ms=8, color=GAN_COLORS[row.Model], mec="white")
    ax.annotate(row.Model, (row[X], row[Y]), xytext=(9, GAN_LABEL_DY[row.Model]), textcoords="offset points", fontsize=8.5)

ax.set(xscale="log", yscale="log", xlim=(0.03, 1300), ylim=(9, 600),
       xlabel="Sampling time (s per 1000 images, log scale)", ylabel="FID-F (log scale)")
ax.set_title("FID-F vs. sampling time (lower left is better)", fontsize=11)
fig.savefig(ROOT / "figures" / "fig08_quality_vs_sampling_time.png", dpi=200, bbox_inches="tight")
