"""Draw the figures of the third study from the results of rounds.py and VERSIONS.md."""
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import rounds
from config import FINAL_TEST, RESULTS
from figures import BLUE, GREY, ORANGE, STYLE

NAMES = {"noaa": "NOAA grid, plain interpolation", "plain": "Stations only", "v4.0": "Model v4.0", rounds.BEST: f"Model {rounds.BEST} (best)"}


def final_scores():
    """The one-time test on 2025."""
    s = pd.concat([pd.read_csv(RESULTS / f"rounds_{r}.csv") for r in ("final", "remote")]).set_index(["run", "model"])
    order = list(NAMES)[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3), sharex=True, sharey=True, layout="constrained")
    end = np.ceil(s[["mean_to", "high_to", "low_to"]].max().max() * 2) / 2 + .7
    for ax, (what, title) in zip(axes, (("mean", "Daily mean"), ("high", "Daily high"), ("low", "Daily low"))):
        for y, m in enumerate(order):
            color = ORANGE if m == rounds.BEST else GREY if m == "noaa" else BLUE
            for run, face, dy in (("final", color, .12), ("remote", "white", -.16)):
                r = s.loc[(run, m)]
                ax.plot([r[what + "_from"], r[what + "_to"]], [y + dy] * 2, color=color, lw=1.4)
                ax.plot(r[what], y + dy, "D" if m == rounds.BEST else "o", mec=color, mfc=face, ms=5.5)
            ax.text(end - .05, y + .12, f"{s.loc[('final', m)][what]:.2f}", ha="right", va="center", fontsize=9)
        ax.set_title(title)
        ax.set_yticks(range(len(order)), [NAMES[m] for m in order])
        ax.grid(axis="x", color="#E3E3E3", lw=.8)
        ax.set_axisbelow(True)
        ax.set_xlim(0, end)
        ax.set_ylim(-.5, len(order) - .5)
    a, b = (plt.Line2D([], [], marker="o", ls="", mec=GREY, mfc=f, ms=5.5) for f in (GREY, "white"))
    fig.legend([a, b], ["Typical place (number shown)", "Remote place"], loc="outside upper right", ncols=2)
    fig.supxlabel(f"Error at hidden stations in {FINAL_TEST}, RMSE (°C), with 95% interval. Lower is better.", fontsize=10)
    return fig


def versions():
    """Every version tried on 2022-2023, kept or not."""
    tried = open("VERSIONS.md", encoding="utf-8").read().split("## Baseline v4")[1].split("### Final test")[0]
    row = re.compile(r"^\| \**(v4\.\d+)\** \| (\S+) \| (.+?) \| \**([\d.]+)\** \|.*\| ([^|]+) \|$")
    v = [m.groups() for m in map(row.match, tried.splitlines()) if m][::-1]
    assert [k[0] for k in v] == list(rounds.VERSIONS)
    fig, ax = plt.subplots(figsize=(9.6, 4.1), layout="constrained")
    best = None
    for n, (name, _, change, error, decision) in enumerate(v):
        kept, error = not decision.strip("* ").startswith("rejected"), float(error)
        ax.plot(error, n, "D" if name == rounds.BEST else "o", ms=7, mec=ORANGE if kept else GREY, mfc=ORANGE if kept else "white")
        if kept:
            if best:
                ax.plot([best[0], best[0], error], [best[1], n, n], color=ORANGE, lw=1.2, zorder=0)
            best = error, n
    ax.set_yticks(range(len(v)), [f"{change}  {name}" for name, _, change, _, _ in v])
    ax.invert_yaxis()
    ax.set_xlabel("Error of daily high and low together on 2022-2023, RMSE (°C). Lower is better.")
    ax.grid(axis="x", color="#E3E3E3", lw=.8)
    ax.set_axisbelow(True)
    marks = [plt.Line2D([], [], marker="o", ls="", ms=7, mec=c, mfc=f) for c, f in ((ORANGE, ORANGE), (GREY, "white"))]
    ax.legend(marks, ["Kept", "Rejected"], loc="lower left", bbox_to_anchor=(0, 1), ncols=2)
    return fig


if __name__ == "__main__":
    plt.rcParams.update(STYLE)
    for name, draw in (("rounds_versions", versions), ("final_scores", final_scores)):
        try:
            draw().savefig(RESULTS / f"{name}.png")
        except FileNotFoundError as missing:
            print("skipped", name, missing)
