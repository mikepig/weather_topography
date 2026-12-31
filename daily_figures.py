"""Draw the daily figures from the results of daily.py and daily_maps.py."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

import daily
import evaluate
from config import AREA, DAILY, DAILY_TEST, RESULTS
from figures import BLUE, GREEN, GREY, ORANGE, STYLE, UINTA

NAMES = {"bilinear": "NOAA grid, plain interpolation", "profile_lapse": "Best formula of round 1",
         "plain": "Stations only", "valley": "Stations, valley-aware",
         "blend_no_noaa": "New model without NOAA", daily.BEST: "New model"}
LOOKS = {"bilinear": (GREY, "s", "-"), "profile_lapse": (BLUE, "o", "--"), "plain": (GREEN, "^", ":"), daily.BEST: (ORANGE, "D", "-")}


def scores():
    """Error at hidden stations for the daily mean, high and low."""
    s = pd.read_csv(RESULTS / "daily_scores_test.csv").set_index(["test", "what", "model"])
    order = list(NAMES)[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.6), sharex=True, sharey=True, layout="constrained")
    for ax, (what, title) in zip(axes, (("mean", "Daily mean"), ("high", "Daily high"), ("low", "Daily low"))):
        for y, m in enumerate(order):
            for test, face, dy in (("main", None, .12), ("remote", "white", -.16)):
                if (test, what, m) in s.index:
                    r, color = s.loc[(test, what, m)], ORANGE if m == daily.BEST else GREY if m in ("bilinear", "profile_lapse") else BLUE
                    ax.plot([r.rmse_low, r.rmse_high], [y + dy] * 2, color=color, lw=1.4)
                    ax.plot(r.rmse, y + dy, "D" if m == daily.BEST else "o", mec=color, mfc=face or color, ms=5.5)
        if what != "mean":
            ax.text(.1, 4.5, "NOAA daily data\nhas no highs or lows", va="center", color=GREY, fontsize=9)
        ax.set_title(title)
        ax.set_yticks(range(len(order)), [NAMES[m] for m in order])
        ax.grid(axis="x", color="#E3E3E3", lw=.8)
        ax.set_axisbelow(True)
        ax.set_xlim(0)
    a, b = (plt.Line2D([], [], marker="o", ls="", mec=GREY, mfc=f, ms=5.5) for f in (GREY, "white"))
    fig.legend([a, b], ["Typical place (nearest station about 20 km away)", "Remote place (about 35 km)"], loc="outside upper right", ncols=2)
    fig.supxlabel(f"Error at hidden stations on every day of {DAILY_TEST}, RMSE (°C), with 95% interval. Lower is better.", fontsize=10)
    return fig


def basin():
    """Error by month over the West, and the Uinta Basin floor day by day."""
    t = daily.Table()
    p = xr.load_dataset(DAILY / "predictions_test_main.nc").to_dataframe()
    month = t.days[p.day].month
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.9), layout="constrained", width_ratios=(1, 1.35))
    for m, (color, marker, ls) in LOOKS.items():
        e = (p[f"{m}_mean"] - p.obs_mean)**2
        a.plot(range(1, 13), np.sqrt(e.groupby(month).mean()), ls, color=color, marker=marker, ms=4, lw=1.4, label=NAMES[m])
    a.set_xticks(range(1, 13), "JFMAMJJASOND")
    a.set_xlabel(f"Month of {DAILY_TEST}")
    a.set_ylabel("Error of the daily mean, RMSE (°C)")
    a.set_title("Whole West: error by month")
    a.set_ylim(0)
    q = p[daily.basin_winter(t, p) & (month <= 2)]
    q = q.groupby(t.days[q.day])[["obs_mean", *(f"{m}_mean" for m in LOOKS)]].mean()
    for m, (color, marker, ls) in LOOKS.items():
        if m != "profile_lapse":
            b.plot(q.index, q[f"{m}_mean"], ls, color=color, lw=1.4)
    b.plot(q.index, q.obs_mean, color="black", lw=2.2, label="Measured")
    b.set_title("Uinta Basin floor in winter: daily mean")
    b.set_ylabel("Temperature (°C)")
    b.xaxis.set_major_locator(plt.matplotlib.dates.DayLocator(bymonthday=(1, 15)))
    b.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%-d %b"))
    b.set_xlabel(f"Day of {DAILY_TEST}")
    for ax in (a, b):
        ax.grid(axis="y", color="#E3E3E3", lw=.8)
        ax.set_axisbelow(True)
    h, l = (sum(x, []) for x in zip(b.get_legend_handles_labels(), a.get_legend_handles_labels()))
    fig.legend(h, l, loc="outside lower center", ncols=5)
    return fig


def maps():
    """The hottest day of the West, and the strongest cold pool in the Uinta Basin."""
    m = xr.open_dataset(DAILY / "maps.nc")
    show = {"bilinear": "NOAA grid, interpolated", "valley": "Stations, valley-aware", daily.BEST: "New model", "prism": "PRISM (reference)"}
    fig, axes = plt.subplots(2, 4, figsize=(9.6, 5.6), layout="constrained")
    for row, k, (s, n, w, e), where in zip(axes, (1, 0), (AREA, UINTA), ("Western US", "Uinta Basin, Utah")):
        part = m.isel(day=k).sel(lat=slice(s, n), lon=slice(w, e))
        lo, hi = np.nanpercentile(np.stack([part[f"{q}_mean"].values for q in show]), [1, 99])
        for ax, (q, title) in zip(row, show.items()):
            im = ax.pcolormesh(part.lon, part.lat, part[f"{q}_mean"], vmin=lo, vmax=hi, cmap="viridis", rasterized=True)
            ax.set_aspect(1 / np.cos(np.radians((s + n) / 2)))
            ax.set_xticks([-120, -110] if s == AREA[0] else [-111, -110])
            ax.set_yticks([35, 40, 45] if s == AREA[0] else [40, 41])
            if ax is not row[0]:
                ax.tick_params(labelleft=False)
            if s == AREA[0]:
                ax.set_title(title)
        row[0].set_ylabel(f"{where}\nLatitude (°N)")
        fig.colorbar(im, ax=row, label=f"{pd.Timestamp(part.day.values):%-d %B %Y}, mean (°C)", extend="both", shrink=.9)
    fig.supxlabel("Longitude (°E)", fontsize=10)
    return fig


if __name__ == "__main__":
    plt.rcParams.update(STYLE)
    for name, draw in (("daily_scores", scores), ("daily_basin", basin), ("daily_maps", maps)):
        draw().savefig(RESULTS / f"{name}.png")
