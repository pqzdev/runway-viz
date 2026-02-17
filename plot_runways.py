"""
Runway orientation visualisation
Each runway is drawn as a short line at its airport location,
oriented by its true heading. In aggregate this reveals prevailing
wind patterns and geographic conventions.

Data: OurAirports (public domain)
"""

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# ── 1. Load & merge ─────────────────────────────────────────────
airports = pd.read_csv("airports.csv")
runways = pd.read_csv("runways.csv")

# Join to get airport lat/lon & metadata alongside runway heading
df = runways.merge(
    airports[["ident", "latitude_deg", "longitude_deg", "type", "iso_country", "continent"]],
    left_on="airport_ident",
    right_on="ident",
    suffixes=("_rwy", "_apt"),
)

# ── 2. Clean ────────────────────────────────────────────────────
# Drop closed runways and heliports
df = df[df["closed"] == 0]
df = df[df["type"].isin(["large_airport", "medium_airport", "small_airport"])]
df = df.dropna(subset=["latitude_deg", "longitude_deg"])


# Derive heading from runway number when true heading is missing
def heading_from_ident(ident):
    """Extract heading from runway identifier like '09', '27L', '36R'."""
    if pd.isna(ident):
        return np.nan
    m = re.match(r"^(\d{1,2})", str(ident).strip())
    if m:
        num = int(m.group(1))
        if 1 <= num <= 36:
            return num * 10.0 if num < 36 else 360.0
    return np.nan


df["heading"] = df["le_heading_degT"]
mask = df["heading"].isna()
df.loc[mask, "heading"] = df.loc[mask, "le_ident"].apply(heading_from_ident)

# Drop any remaining without heading
df = df.dropna(subset=["heading"])

# Keep only the longest (main) runway per airport
df = df.sort_values("length_ft", ascending=False).drop_duplicates(subset="airport_ident", keep="first")

# Prefer threshold coords when available, fall back to airport coords
df["lat"] = df["le_latitude_deg"].fillna(df["latitude_deg"])
df["lon"] = df["le_longitude_deg"].fillna(df["longitude_deg"])

print(f"Total runways to plot: {len(df):,}")
print(f"Countries: {df['iso_country'].nunique()}")
print()

# ── 3. Region definitions ───────────────────────────────────────
regions = {
    "World": {
        "extent": [-180, 180, -70, 82],
        "proj": ccrs.Robinson(),
        "line_len": 3.6,
        "lw": 0.5,
        "alpha": 0.15,
        "figsize": (20, 10),
    },
    "CONUS": {
        "extent": [-130, -65, 23, 52],
        "proj": ccrs.AlbersEqualArea(central_longitude=-96, central_latitude=37.5),
        "line_len": 1.05,
        "lw": 0.7,
        "alpha": 0.25,
        "figsize": (16, 10),
        "filter": lambda d: (
            (d["iso_country"] == "US")
            & (d["latitude_deg"].between(23, 52))
            & (d["longitude_deg"].between(-130, -65))
        ),
    },
    "Europe": {
        "extent": [-12, 40, 35, 72],
        "proj": ccrs.AlbersEqualArea(central_longitude=15, central_latitude=52),
        "line_len": 0.75,
        "lw": 0.7,
        "alpha": 0.3,
        "figsize": (14, 12),
        "filter": lambda d: (
            (d["continent"] == "EU")
            & (d["latitude_deg"].between(34, 73))
            & (d["longitude_deg"].between(-13, 41))
        ),
    },
    "Australia": {
        "extent": [112, 155, -45, -9],
        "proj": ccrs.PlateCarree(),
        "line_len": 1.05,
        "lw": 0.8,
        "alpha": 0.35,
        "figsize": (14, 10),
        "filter": lambda d: d["iso_country"] == "AU",
    },
}


def make_segments(lats, lons, headings, half_len):
    """Return an (N, 2, 2) array of line segments in lon/lat coords."""
    rad = np.deg2rad(headings)
    dx = half_len * np.sin(rad)
    dy = half_len * np.cos(rad)
    x0, y0 = lons - dx, lats - dy
    x1, y1 = lons + dx, lats + dy
    segs = np.stack([np.column_stack([x0, y0]),
                     np.column_stack([x1, y1])], axis=1)
    return segs


# ── 4. Plot each region ─────────────────────────────────────────
for name, cfg in regions.items():
    sub = df[cfg["filter"](df)] if "filter" in cfg else df
    if sub.empty:
        continue

    half = cfg["line_len"] / 2
    segs = make_segments(
        sub["lat"].values, sub["lon"].values,
        sub["heading"].values, half,
    )

    fig, ax = plt.subplots(
        figsize=cfg["figsize"],
        subplot_kw={"projection": cfg["proj"]},
    )
    ax.set_extent(cfg["extent"], crs=ccrs.PlateCarree())

    # Background map
    ax.add_feature(cfeature.LAND, facecolor="#f0efe9", edgecolor="none")
    ax.add_feature(cfeature.OCEAN, facecolor="#d6eaf8", edgecolor="none")
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, edgecolor="#999999")
    ax.add_feature(cfeature.COASTLINE, linewidth=0.4, edgecolor="#888888")
    if name != "World":
        ax.add_feature(cfeature.STATES, linewidth=0.15, edgecolor="#bbbbbb")

    # Runway ticks – low alpha so overlapping lines accumulate darker
    lc = LineCollection(
        segs,
        transform=ccrs.PlateCarree(),
        linewidths=cfg["lw"],
        colors="black",
        alpha=cfg["alpha"],
        zorder=5,
    )
    ax.add_collection(lc)

    ax.set_title(
        f"Runway orientations — {name}  ({len(sub):,} runways)",
        fontsize=14, fontweight="bold", pad=12,
    )
    ax.text(
        0.99, 0.01,
        "Data: OurAirports (public domain)",
        transform=ax.transAxes, fontsize=7,
        ha="right", va="bottom", color="#888888",
    )

    out = f"runways_{name.lower()}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out}  ({len(sub):,} runways)")

print("\nDone!")
