"""Draw the figures from the results of evaluate.py and maps.py."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

import evaluate
from config import AREA, DATA, RESULTS, TEST_YEAR

NAMES = {
    "bilinear": "NOAA grid, plain interpolation", "fixed_lapse": "Fixed lapse rate",
    "monthly_lapse": "Monthly lapse rate", "local_lapse": "Local lapse rate",
    "toposcale": "TopoSCALE", "profile_lapse": "Profile lapse rate (best of round 1)",
    "redcapp": "REDCAPP", "stations_only": "Stations only, no NOAA",
    "trees": "Trees, no same-month stations", "stations_valley": "Stations, valley-aware, no NOAA",
    "blend_no_noaa": "Blend without NOAA", "blend": "Blend (new model)",
}
GREY, BLUE, ORANGE, GREEN = "#6B6B6B", "#0072B2", "#D55E00", "#009E73"
STYLE = {"font.size": 10, "axes.titlesize": 11, "axes.titlelocation": "left", "axes.labelsize": 10,
         "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9, "legend.frameon": False,
         "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight"}
UINTA = (39.6, 41.2, -111.2, -109.0)  # south, north, west, east


def maps(month=1):
    """The whole West, and a close look at the Uinta Basin."""
    m = xr.open_dataset(DATA / f"maps_{TEST_YEAR}.nc").sel(month=month)
    show = {"bilinear": "NOAA grid, interpolated", "profile_lapse": "Best of round 1",
            evaluate.BEST: "New model (blend)", "prism": "PRISM (reference)"}
    fig, axes = plt.subplots(2, 4, figsize=(9.6, 5.6), layout="constrained")
    for row, (s, n, w, e) in zip(axes, (AREA, UINTA)):
        part = m.sel(lat=slice(s, n), lon=slice(w, e))
        lo, hi = np.nanpercentile(np.stack([part[k].values for k in show]), [1, 99])
        for ax, (k, title) in zip(row, show.items()):
            im = ax.pcolormesh(part.lon, part.lat, part[k], vmin=lo, vmax=hi, cmap="viridis", rasterized=True)
            ax.set_aspect(1 / np.cos(np.radians((s + n) / 2)))
            ax.set_xticks([-120, -110] if s == AREA[0] else [-111, -110])
            ax.set_yticks([35, 40, 45] if s == AREA[0] else [40, 41])
            if ax is not row[0]:
                ax.tick_params(labelleft=False)
            if s == AREA[0]:
                ax.set_title(title)
                ax.plot([UINTA[2], UINTA[3], UINTA[3], UINTA[2], UINTA[2]],
                        [UINTA[0], UINTA[0], UINTA[1], UINTA[1], UINTA[0]], color="white", lw=1.2)
        row[0].set_ylabel("Western US\nLatitude (°N)" if s == AREA[0] else "Uinta Basin, Utah\nLatitude (°N)")
        when = pd.Timestamp(TEST_YEAR, month, 1).strftime("%B %Y")
        fig.colorbar(im, ax=row, label=f"{when} mean (°C)", extend="both", shrink=0.9)
    fig.supxlabel("Longitude (°E)", fontsize=10)
    return fig


def scores():
    """Error at hidden stations in the test year, near stations and far from them."""
    s = pd.read_csv(RESULTS / "scores_test.csv").set_index(["test", "model"])
    order = list(NAMES)[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.4), sharex=True, sharey=True, layout="constrained")
    for ax, (test, title) in zip(axes, (("main", "Typical place (station about 19 km away)"),
                                        ("remote", "Remote place (about 34 km away)"))):
        for y, m in enumerate(order):
            r = s.loc[(test, m)]
            color, marker = ((ORANGE, "D") if m == evaluate.BEST else (BLUE, "o") if m in evaluate.LEARNED else (GREY, "s"))
            ax.plot([r.rmse_low, r.rmse_high], [y, y], color=color, lw=1.6)
            ax.plot(r.rmse, y, marker, color=color, ms=6)
        ax.set_title(title)
        ax.set_yticks(range(len(order)), [NAMES[m] for m in order])
        ax.grid(axis="x", color="#E3E3E3", lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlim(0, 3)
    fig.supxlabel(f"Error at hidden stations in {TEST_YEAR}, RMSE (°C), with 95% interval. Lower is better.", fontsize=10)
    return fig


def valleys():
    """Winter error by where the station sits, and error by month."""
    p = pd.read_csv(DATA / "predictions_test_main.csv")
    looks = {"bilinear": (GREY, "s", "-"), "profile_lapse": (BLUE, "o", "--"),
             "stations_only": (GREEN, "^", ":"), evaluate.BEST: (ORANGE, "D", "-")}
    names = ["500+ m below", "200-500 m below", "within 200 m", "200-500 m above", "500+ m above"]
    p["place"] = pd.cut(p.above_coarse, [-np.inf, -500, -200, 200, 500, np.inf], labels=names)
    winter = p[p.month.isin((12, 1, 2))]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.2, 4.0), layout="constrained")
    for k, (m, (color, marker, ls)) in enumerate(looks.items()):
        for y, place in enumerate(names):
            q = winter[winter.place == place]
            lo, hi = evaluate.bootstrap(q, m)
            a.plot([lo, hi], [y + 0.24 - 0.16 * k] * 2, color=color, lw=1.4)
            a.plot(evaluate.score(q, m)["rmse"], y + 0.24 - 0.16 * k, marker, color=color, ms=5)
        by = [evaluate.score(q, m)["rmse"] for _, q in p.groupby("month")]
        b.plot(range(1, 13), by, ls, color=color, marker=marker, ms=4, lw=1.4, label=NAMES[m])
    n = winter.groupby("place", observed=True).STATION.nunique()
    a.set_yticks(range(5), [f"{x}\n({n[x]} stations)" for x in names])
    a.set_title("Winter error by station height")
    a.set_ylabel("Station height vs coarse terrain")
    b.set_title("Error by month")
    b.set_xticks(range(1, 13), "JFMAMJJASOND")
    b.set_xlabel(f"Month of {TEST_YEAR}")
    b.set_ylabel("RMSE at hidden stations (°C)")
    a.set_xlabel("RMSE at hidden stations (°C)")
    a.set_xlim(0)
    b.set_ylim(0)
    for ax, axis in ((a, "x"), (b, "y")):
        ax.grid(axis=axis, color="#E3E3E3", lw=0.8)
        ax.set_axisbelow(True)
    fig.legend(*b.get_legend_handles_labels(), loc="outside lower center", ncols=2)
    return fig


if __name__ == "__main__":
    plt.rcParams.update(STYLE)
    for name, draw in (("maps_west", maps), ("scores_west", scores), ("valleys_and_months", valleys)):
        draw().savefig(RESULTS / f"{name}.png")
