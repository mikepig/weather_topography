"""Draw the figures of the third study from the results of rounds.py and VERSIONS.md."""
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

import rounds
from config import AREA, FINAL_TEST, RESULTS, ROUNDS
from figures import BLUE, GREY, ORANGE, STYLE, UINTA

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


def round_maps():
    """The hottest day of the West, and the strongest cold pool in the Uinta Basin with its stations."""
    m, t = xr.open_dataset(ROUNDS / "maps.nc"), rounds.Table(final=True)
    show = {"noaa": "NOAA grid, interpolated", "valley": "Station field (step 2)", rounds.BEST: f"This model ({rounds.BEST})", "prism": "PRISM (for comparison)"}
    fig, axes = plt.subplots(2, 4, figsize=(9.6, 5.6), layout="constrained")
    for row, k, (s, n, w, e), where in zip(axes, (1, 0), (AREA, UINTA), ("Western US", "Uinta Basin, Utah")):
        part = m.isel(day=k).sel(lat=slice(s, n), lon=slice(w, e))
        day = pd.Timestamp(part.day.values)
        lo, hi = np.nanpercentile(np.stack([part[f"{q}_mean"].values for q in show]), [1, 99])
        look = dict(vmin=lo, vmax=hi, cmap="viridis")
        for ax, (q, title) in zip(row, show.items()):
            im = ax.pcolormesh(part.lon, part.lat, part[f"{q}_mean"], rasterized=True, **look)
            if where != "Western US":  # the readings that the model used
                d, everyone = int(np.flatnonzero(t.days == day)[0]), np.ones(len(t.sites), bool)
                read = (t.readings(rounds.MODE, "high", d, everyone) + t.readings(rounds.MODE, "low", d, everyone)) / 2
                inside = np.isfinite(read) & t.sites.LATITUDE.between(s, n).values & t.sites.LONGITUDE.between(w, e).values
                for i, marker in ((inside & ~t.volunteer[:, d], "o"), (inside & t.volunteer[:, d], "s")):
                    ax.scatter(t.sites.LONGITUDE[i], t.sites.LATITUDE[i], c=read[i], s=26, marker=marker, ec="white", lw=1, **look)
                ax.set_xlim(w, e)
                ax.set_ylim(s, n)
            ax.set_aspect(1 / np.cos(np.radians((s + n) / 2)))
            ax.set_xticks([-120, -110] if where == "Western US" else [-111, -110])
            ax.set_yticks([35, 40, 45] if where == "Western US" else [40, 41])
            if ax is not row[0]:
                ax.tick_params(labelleft=False)
            if where == "Western US":
                ax.set_title(title)
            else:
                ax.set_xlabel("Longitude (°E)")
        row[0].set_ylabel(f"{where}\nLatitude (°N)")
        fig.colorbar(im, ax=row, label=f"{day:%-d %B %Y}, mean (°C)", extend="both", shrink=.9)
    marks = [plt.Line2D([], [], marker=k, ls="", ms=5.5, mec=GREY, mfc="white") for k in "os"]
    fig.legend(marks, ["Station with a midnight day", "Volunteer, reading moved to the midnight day"], loc="outside lower center", ncols=2)
    return fig


if __name__ == "__main__":
    plt.rcParams.update(STYLE)
    for name, draw in (("rounds_versions", versions), ("final_scores", final_scores), ("round_maps", round_maps)):
        try:
            draw().savefig(RESULTS / f"{name}.png")
        except FileNotFoundError as missing:
            print("skipped", name, missing)
