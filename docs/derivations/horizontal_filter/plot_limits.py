"""Draw the finite-grid ceilings and the short-wave diagnostics separately."""

import csv

import matplotlib as mpl
import numpy as np

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

with open("crossings.csv") as f:
    data = list(csv.DictReader(f))
ink = "#142d43"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.edgecolor": "#aabcc9",
    }
)
fig, axs = plt.subplots(2, 2, figsize=(10.2, 7.3), sharex=True, sharey=True)
fig.subplots_adjust(
    left=0.117, right=0.97, bottom=0.17, top=0.775, hspace=0.34, wspace=0.14
)
fig.text(
    0.04,
    0.945,
    "RK3 stability with the horizontal acoustic filter",
    fontweight="bold",
    fontsize=19,
)
fig.text(
    0.04,
    0.903,
    "Dry linear model   /   45° wind   /   Δh ÷ Δz = 50   /   Two vertical implicit solves per stage",
    fontsize=11,
)
lines = []
for i, (mode, label) in enumerate(
    [("tile", "96 × 96 × 26 periodic grid"), ("full", "Short horizontal waves")]
):
    for j, flux in enumerate(["hllc", "lmars"]):
        ax = axs[i, j]
        ax.set_title(
            f"{flux.upper()}    ·    {label}", fontsize=11.5, loc="left", weight="bold"
        )
        for k, (method, name, color, mk) in enumerate(
            [
                ("current", "Three sweeps or folded convolution", "#ad4c24", "s"),
                ("wind32", "Wide gather or optimized convolution", "#006f80", "o"),
            ]
        ):
            pts = [
                (float(row["mach"]), float(row["last_pass"]))
                for row in data
                if row["modes"] == mode
                and int(row["aspect"]) == 50
                and row["method"] == method
                and (row["solver"] == flux or float(row["mach"]) == 0)
            ]
            assert len(pts) == 8
            x, y = zip(*sorted(pts))
            (g,) = ax.plot(
                x,
                y,
                color=color,
                label=name,
                marker=mk,
                ms=(7 if not k else 5),
                markerfacecolor="white" if k == 0 else color,
                lw=1.9,
                linestyle="-" if k else "--",
            )
            if i == 0 and j == 0:
                lines.append(g)
        ax.set_xticks(np.arange(0, 0.81, 0.1))
        ax.set_yticks(np.arange(1.5, 1.81, 0.1))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.set_ylim(1.475, 1.84)
        ax.set_xlim(-0.02, 0.82)
        ax.grid(axis="y", c="#d2dfe4", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        if i == 1:
            ax.set_xlabel("Total wind Mach number")
        if j == 0:
            ax.set_ylabel("Configured CFL")
fig.legend(
    handles=lines,
    loc="upper left",
    bbox_to_anchor=(0.03, 0.88),
    frameon=False,
    ncol=2,
    columnspacing=3,
)
fig.text(
    0.04,
    0.065,
    "The upper panels include all discrete modes. The lower panels scan continuous angles with a wavelength of",
    fontsize=9.5,
)
fig.text(
    0.04,
    0.038,
    "at most eight cells along either horizontal axis. The scan ends at 1.80. Production SNAPy caps the CFL at 1.50.",
    fontsize=9.5,
)
fig.savefig("limits.png", dpi=160, facecolor="white")
fig.savefig("limits.pdf", facecolor="white")
