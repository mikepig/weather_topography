"""Draw the comparison figures from the results."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import compare
import models
from config import REGIONS, RESULTS

NAMES = {
    "nearest": "Raw 32 km cell", "bilinear": "Plain interpolation",
    "fixed_lapse": "Fixed lapse rate", "monthly_lapse": "Monthly lapse rate",
    "local_lapse": "Local lapse rate", "profile_lapse": "Profile lapse rate",
    "toposcale": "TopoSCALE", "kriging": "Kriging with elevation",
    "prism_800m": "PRISM 800 m (uses stations)",
}
PLACES = {"UT": "Utah", "AZ": "Arizona", "CA": "California"}
FLAT, TOPO, REF = "#6B6B6B", "#0072B2", "#D55E00"
STYLE = {"font.size": 10, "axes.titlesize": 11, "axes.titlelocation": "left", "axes.labelsize": 10,
         "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9, "legend.frameon": False,
         "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight"}


def maps(model, region="UT", months=(1, 7)):
    """Coarse input, model and fine reference side by side."""
    c = models.Coarse()
    grid, *_, points = compare.load_region(region)
    n = grid["truth"][0].size
    lon, lat = grid["lon"], grid["lat"]
    fig, axes = plt.subplots(len(months), 3, figsize=(8.2, 4.9), sharex=True, sharey=True, layout="constrained")
    for row, m in zip(axes, months):
        panels = [models.nearest(c, m, *points)[:n].reshape(grid["shape"]),
                  models.MODELS[model](c, m, *points)[:n].reshape(grid["shape"]), grid["truth"][m - 1]]
        lo, hi = np.percentile(np.stack(panels), [0.5, 99.5])
        for ax, t in zip(row, panels):
            im = ax.pcolormesh(lon, lat, t, vmin=lo, vmax=hi, cmap="viridis", rasterized=True)
            ax.set_aspect(1 / np.cos(np.radians(lat.mean())))
        month = pd.Timestamp(2023, m, 1).strftime("%B")
        fig.colorbar(im, ax=row, label=f"{month} mean temperature (°C)", extend="both", shrink=0.9)
        row[0].set_ylabel("Latitude (°N)")
    for ax, title in zip(axes[0], ("NOAA coarse grid (32 km)", f"Model: {NAMES[model]}", "Fine reference (PRISM)")):
        ax.set_title(title)
    for ax in axes[-1]:
        ax.set_xlabel("Longitude (°E)")
        ax.set_xticks(np.arange(np.ceil(lon.min()) + 1, lon.max() - 0.5))
    return fig


def station_error():
    """Error at stations for every model, with 95% intervals."""
    s = pd.read_csv(RESULTS / "scores_stations.csv")
    s = s[s.month == "all"].set_index(["region", "model"])
    order = list(NAMES)[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.9), sharex=True, sharey=True, layout="constrained")
    for ax, region in zip(axes, REGIONS):
        for y, m in enumerate(order):
            r = s.loc[(region, m)]
            color, marker = ((REF, "D") if m == "prism_800m" else
                             (FLAT, "s") if m in ("nearest", "bilinear") else (TOPO, "o"))
            ax.plot([r.rmse_low, r.rmse_high], [y, y], color=color, lw=1.6)
            ax.plot(r.rmse, y, marker, color=color, ms=6)
        ax.set_title(f"{PLACES[region]} ({int(r.stations)} stations)")
        ax.set_yticks(range(len(order)), [NAMES[m] for m in order])
        ax.grid(axis="x", color="#E3E3E3", lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlim(0, 4.6)
    axes[1].set_xlabel("Error at stations, RMSE (°C), with 95% interval. Lower is better.")
    return fig


def by_height(model):
    """Station error by height compared with the coarse terrain."""
    h = pd.read_csv(RESULTS / "by_height.csv").set_index(["region", "model", "height"]).sort_index()
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.9), sharex=True, sharey=True, layout="constrained")
    for ax, region in zip(axes, REGIONS):
        for m, color, marker, dy in (("bilinear", FLAT, "s", -0.14), (model, TOPO, "o", 0.14)):
            r = h.loc[(region, m)].reindex(compare.HEIGHT_NAMES)
            y = np.arange(len(r)) + dy
            ax.hlines(y, r.rmse_low, r.rmse_high, color=color, lw=1.6)
            few = r.rmse_low.isna()
            ax.plot(r.rmse[~few], y[~few], marker, color=color, ms=6, label=NAMES[m])
            ax.plot(r.rmse[few], y[few], marker, color=color, mfc="white", ms=6)
        for y, k in enumerate(r.stations):
            ax.text(0.98, y, f"n={k}", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=9)
        ax.set_title(PLACES[region])
        ax.set_yticks(range(len(r)), r.index)
        ax.grid(axis="x", color="#E3E3E3", lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlim(0, 8.6)
        ax.set_xticks([0, 2, 4, 6])
    axes[0].set_ylabel("Station height vs coarse terrain")
    axes[1].set_xlabel("Error at stations, RMSE (°C), with 95% interval. Lower is better.")
    axes[0].plot([], [], "o", color="black", mfc="white", ms=6, label="Open mark: under 10 stations, no interval")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    return fig


if __name__ == "__main__":
    plt.rcParams.update(STYLE)
    best = "profile_lapse"  # lowest station error in all three regions
    for name, fig in (("maps_UT", maps(best)), ("station_error", station_error()), ("by_height", by_height(best))):
        fig.savefig(RESULTS / f"{name}.png")
