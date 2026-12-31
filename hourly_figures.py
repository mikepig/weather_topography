"""Draw the figures of the hourly study from the results of hourly.py."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import hourly
from config import HOURLY_TEST, RESULTS
from figures import BLUE, GREY, ORANGE, STYLE

NAMES = {"noaa.grid": "NOAA grid, plain interpolation", f"{hourly.CHOICE}.plain": "Stations only",
         "as_reported.model": "Daily model as before", f"{hourly.CHOICE}.model": "Same day for every station"}


def scores():
    """Error at hidden stations that report a midnight-to-midnight day."""
    s = pd.concat([pd.read_csv(RESULTS / f"hourly_scores_{r}.csv") for r in ("test", "remote")]).set_index(["run", "what", "model"])
    order = list(NAMES)[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3), sharex=True, sharey=True, layout="constrained")
    for ax, (what, title) in zip(axes, (("mean", "Daily mean"), ("high", "Daily high"), ("low", "Daily low"))):
        for y, m in enumerate(order):
            color = ORANGE if m == order[0] else GREY if m == "noaa.grid" else BLUE
            for run, face, dy in (("test", color, .12), ("remote", "white", -.16)):
                r = s.loc[(run, what, m)]
                ax.plot([r.rmse_low, r.rmse_high], [y + dy] * 2, color=color, lw=1.4)
                ax.plot(r.rmse, y + dy, "D" if m == order[0] else "o", mec=color, mfc=face, ms=5.5)
            ax.text(4.75, y + .12, f"{s.loc[('test', what, m)].rmse:.2f}", ha="right", va="center", fontsize=9)
        ax.set_title(title)
        ax.set_yticks(range(len(order)), [NAMES[m] for m in order])
        ax.grid(axis="x", color="#E3E3E3", lw=.8)
        ax.set_axisbelow(True)
        ax.set_xlim(0, 4.8)
        ax.set_ylim(-.5, len(order) - .5)
    a, b = (plt.Line2D([], [], marker="o", ls="", mec=GREY, mfc=f, ms=5.5) for f in (GREY, "white"))
    fig.legend([a, b], ["Typical place (number shown)", "Remote place"], loc="outside upper right", ncols=2)
    fig.supxlabel(f"Error at hidden stations in {HOURLY_TEST}, RMSE (°C), with 95% interval. Lower is better.", fontsize=10)
    return fig


def reading_hour():
    """How far a day that ends at another hour is from the midnight-to-midnight day."""
    t = hourly.Table()
    test = t.days.year == HOURLY_TEST
    fig, ax = plt.subplots(figsize=(6.4, 3.4), layout="constrained")
    for what, color, marker in (("high", ORANGE, "o"), ("low", BLUE, "s")):
        g = np.sqrt([np.nanmean(k[:, test]**2) for k in t.gap[what]])
        parts = (t.hours < 11, t.hours >= 11) if what == "high" else (t.hours > 0,)  # highs read before 11 belong to the day before
        for part in parts:
            ax.plot(t.hours[part], g[part], color=color, marker=marker, ms=5, lw=1.8)
        k = list(t.hours).index(13 if what == "high" else 6)
        ax.text(t.hours[k] + .4, g[k] + .12, f"Daily {what}", va="bottom", fontsize=10)
    ax.set_xticks([5, 7, 9, 11, 13, 15, 17, 19, 21, 23])
    ax.set_xlabel("Hour at which the reader closes the day (standard time)")
    ax.set_ylabel("Typical difference (°C)")
    ax.set_title(f"Distance from the midnight-to-midnight day, {HOURLY_TEST}")
    ax.set_ylim(0, 4)
    ax.grid(axis="y", color="#E3E3E3", lw=.8)
    ax.set_axisbelow(True)
    return fig


if __name__ == "__main__":
    plt.rcParams.update(STYLE)
    for name, draw in (("hourly_scores", scores), ("reading_hour", reading_hour)):
        draw().savefig(RESULTS / f"{name}.png")
