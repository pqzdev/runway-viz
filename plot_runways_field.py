"""
Runway orientation field visualisation
Uses hierarchical clustering to group nearby airports, then draws
one oriented line per cluster at the cluster centroid. Cluster size
controls line thickness and opacity.

Data: OurAirports (public domain)
"""

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.cluster.hierarchy import fclusterdata
from scipy.spatial import cKDTree

# ── 1. Load & wrangle ──────────────────────────────────────────
airports = pd.read_csv("airports.csv")
runways = pd.read_csv("runways.csv")

df = runways.merge(
    airports[["ident", "latitude_deg", "longitude_deg", "type", "iso_country", "continent"]],
    left_on="airport_ident",
    right_on="ident",
    suffixes=("_rwy", "_apt"),
)

df = df[df["closed"] == 0]
df = df[df["type"].isin(["large_airport", "medium_airport", "small_airport"])]
df = df.dropna(subset=["latitude_deg", "longitude_deg"])


def heading_from_ident(ident):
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
df = df.dropna(subset=["heading"])

# Keep only the longest runway per airport
df = df.sort_values("length_ft", ascending=False).drop_duplicates(
    subset="airport_ident", keep="first"
)

df["lat"] = df["le_latitude_deg"].fillna(df["latitude_deg"])
df["lon"] = df["le_longitude_deg"].fillna(df["longitude_deg"])

print(f"Total airports: {len(df):,}")


# ── 2. Cluster and compute circular mean ───────────────────────
def cluster_orientations(lats, lons, headings, max_dist_deg=0.5):
    """
    Cluster airports using hierarchical clustering (complete linkage)
    with a max distance cutoff in degrees, then compute circular mean
    heading and centroid per cluster.

    Returns DataFrame with columns: lat, lon, heading, strength, count
    """
    coords = np.column_stack([lats, lons])

    if len(coords) < 2:
        return pd.DataFrame({
            "lat": lats, "lon": lons,
            "heading": headings % 180,
            "strength": np.ones(len(lats)),
            "count": np.ones(len(lats), dtype=int),
        })

    labels = fclusterdata(coords, t=max_dist_deg, criterion="distance", method="complete")

    # Doubled-angle trick for bidirectional orientations
    theta = np.deg2rad(headings * 2)

    results = []
    for label in np.unique(labels):
        mask = labels == label
        n = mask.sum()

        clat = lats[mask].mean()
        clon = lons[mask].mean()

        s = np.sin(theta[mask]).sum()
        c = np.cos(theta[mask]).sum()
        mean_hdg = (np.rad2deg(np.arctan2(s, c)) / 2) % 180

        strength = np.sqrt(s**2 + c**2) / n

        results.append({
            "lat": clat, "lon": clon,
            "heading": mean_hdg,
            "strength": strength, "count": n,
        })

    return pd.DataFrame(results)


# ── 3. Region definitions ──────────────────────────────────────
regions = {
    "World": {
        "extent": [-180, 180, -70, 82],
        "proj": ccrs.Robinson(),
        "max_dist_deg": 1.5,
        "line_len": 2.0,
        "lw": 0.6,
        "figsize": (20, 10),
    },
    "CONUS": {
        "extent": [-130, -65, 23, 52],
        "proj": ccrs.AlbersEqualArea(central_longitude=-96, central_latitude=37.5),
        "max_dist_deg": 0.5,
        "line_len": 0.5,
        "lw": 0.8,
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
        "max_dist_deg": 0.5,
        "line_len": 0.5,
        "lw": 0.8,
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
        "max_dist_deg": 0.7,
        "line_len": 0.8,
        "lw": 0.9,
        "figsize": (14, 10),
        "filter": lambda d: d["iso_country"] == "AU",
    },
}


# ── 4. Plot ─────────────────────────────────────────────────────
for name, cfg in regions.items():
    sub = df[cfg["filter"](df)].copy() if "filter" in cfg else df.copy()
    if sub.empty:
        continue

    print(f"Clustering {name} ({len(sub):,} airports)...", end=" ", flush=True)
    clusters = cluster_orientations(
        sub["lat"].values, sub["lon"].values, sub["heading"].values,
        max_dist_deg=cfg["max_dist_deg"],
    )
    print(f"{len(clusters):,} clusters")

    # Compute nearest-neighbour distance for each cluster centroid
    coords = np.column_stack([clusters["lat"].values, clusters["lon"].values])
    if len(coords) > 1:
        tree = cKDTree(coords)
        nn_dist, _ = tree.query(coords, k=2)  # k=2: self + nearest
        nn_dist = nn_dist[:, 1]  # distance to nearest neighbour (degrees)
    else:
        nn_dist = np.array([cfg["line_len"]])

    # Build line segments
    segments = []
    alphas = []
    linewidths = []

    max_count = clusters["count"].max()
    base_lw = cfg["lw"]
    base_len = cfg["line_len"]

    for i, (_, row) in enumerate(clusters.iterrows()):
        # Line length scales with nearest-neighbour distance:
        # closer clusters → shorter lines, sparser → longer
        # Clamp between 0.5x and 2x the base length
        nn = nn_dist[i]
        len_scale = np.clip(nn / (base_len * 0.8), 0.5, 2.0)
        half = base_len * len_scale / 2

        rad = np.deg2rad(row["heading"])
        dx = half * np.sin(rad)
        dy = half * np.cos(rad)
        cx, cy = row["lon"], row["lat"]

        segments.append([(cx - dx, cy - dy), (cx + dx, cy + dy)])

        c_norm = row["count"] / max_count
        # Alpha and linewidth both scale with cluster size
        alphas.append(min(0.4 + 0.6 * np.sqrt(c_norm), 1.0))
        linewidths.append(base_lw * (0.5 + 2.5 * np.sqrt(c_norm)))

    fig, ax = plt.subplots(
        figsize=cfg["figsize"],
        subplot_kw={"projection": cfg["proj"]},
    )
    ax.set_extent(cfg["extent"], crs=ccrs.PlateCarree())

    ax.add_feature(cfeature.LAND, facecolor="#f0efe9", edgecolor="none")
    ax.add_feature(cfeature.OCEAN, facecolor="#d6eaf8", edgecolor="none")
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, edgecolor="#999999")
    ax.add_feature(cfeature.COASTLINE, linewidth=0.4, edgecolor="#888888")
    if name != "World":
        ax.add_feature(cfeature.STATES, linewidth=0.15, edgecolor="#bbbbbb")

    colors = [(0.9, 0.4, 0.0, a) for a in alphas]  # orange
    lc = LineCollection(
        segments,
        transform=ccrs.PlateCarree(),
        linewidths=linewidths,
        colors=colors,
        zorder=5,
    )
    ax.add_collection(lc)

    n_airports = len(sub)
    ax.set_title(
        f"Runway orientation field — {name}  ({n_airports:,} airports)",
        fontsize=14, fontweight="bold", pad=12,
    )
    ax.text(
        0.99, 0.01,
        "Airport data: OurAirports (public domain)  |  Map: Natural Earth  |  Made with Claude Code & Python",
        transform=ax.transAxes, fontsize=6,
        ha="right", va="bottom", color="#888888",
    )

    out = f"runways_field_{name.lower()}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved {out}")

print("\nDone!")
