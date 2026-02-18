"""
Compare two methods for averaging bidirectional line orientations (0–179°).

Methods:
  A  Naïve arithmetic mean
  B  Doubled-angle circular mean
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


# ── Averaging functions ───────────────────────────────────────────────────────

def naive_mean(a, b):
    return (a + b) / 2 % 180


def doubled_angle_mean(a, b):
    theta = np.deg2rad(np.array([a, b]) * 2)
    s, c = np.sin(theta).mean(), np.cos(theta).mean()
    return np.rad2deg(np.arctan2(s, c) / 2) % 180


# ── Grid ──────────────────────────────────────────────────────────────────────

angles = np.arange(0, 180, 10)
N = len(angles)

METHODS = [
    ("Naïve mean",         naive_mean,         "#e74c3c", 3.2, 0.85),
    ("Doubled-angle mean", doubled_angle_mean, "#3498db", 1.5, 0.85),
]

CELL       = 1.0
STROKE     = 0.28
INPUT_HALF = 0.38
TICK_HALF  = 0.35

BG_DARK  = "#0d1117"
BG_CELL  = "#161b22"
GRID_COL = "#21262d"

fig, ax = plt.subplots(figsize=(11, 11))
fig.patch.set_facecolor(BG_DARK)
ax.set_facecolor(BG_CELL)

for k in range(N + 1):
    ax.axhline(k * CELL, color=GRID_COL, lw=0.5, zorder=1)
    ax.axvline(k * CELL, color=GRID_COL, lw=0.5, zorder=1)

for i, ai in enumerate(angles):
    for j, aj in enumerate(angles):

        cx = j * CELL + CELL / 2
        cy = i * CELL + CELL / 2

        # Input strokes A and B — grey dashed, behind results
        for angle in (ai, aj):
            r = np.deg2rad(angle)
            sx, sy = INPUT_HALF * np.sin(r), INPUT_HALF * np.cos(r)
            ax.plot(
                [cx - sx, cx + sx], [cy - sy, cy + sy],
                color="#aaaaaa", lw=1.0, alpha=0.6,
                linestyle=(0, (2, 1.5)),
                solid_capstyle="round", zorder=2,
            )

        for _label, fn, colour, lw, alpha in METHODS:
            avg = fn(float(ai), float(aj))
            rad = np.deg2rad(avg)
            dx, dy = STROKE * np.sin(rad), STROKE * np.cos(rad)
            ax.plot(
                [cx - dx, cx + dx], [cy - dy, cy + dy],
                color=colour, lw=lw, alpha=alpha,
                solid_capstyle="round", zorder=3,
            )

ax.set_xlim(-CELL, N * CELL)
ax.set_ylim(-CELL, N * CELL)
ax.set_aspect("equal")
ax.axis("off")

# ── Axis tick strokes ─────────────────────────────────────────────────────────
TICK_OFFSET = 0.55

for k, angle in enumerate(angles):
    rad = np.deg2rad(angle)
    dx, dy = TICK_HALF * np.sin(rad), TICK_HALF * np.cos(rad)

    cx = k * CELL + CELL / 2
    ax.plot([cx - dx, cx + dx], [-TICK_OFFSET - dy, -TICK_OFFSET + dy],
            color="white", lw=2.0, alpha=0.7, solid_capstyle="round")
    ax.text(cx, -TICK_OFFSET - 0.42, f"{angle:.0f}°",
            color="white", fontsize=5.5, alpha=0.6,
            ha="center", va="top")

    cy = k * CELL + CELL / 2
    ax.plot([-TICK_OFFSET - dx, -TICK_OFFSET + dx], [cy - dy, cy + dy],
            color="white", lw=2.0, alpha=0.7, solid_capstyle="round")
    ax.text(-TICK_OFFSET - 0.42, cy, f"{angle:.0f}°",
            color="white", fontsize=5.5, alpha=0.6,
            ha="right", va="center")

ax.text(N * CELL / 2, -CELL * 0.95, "Angle B",
        color="white", fontsize=10, ha="center", va="center", alpha=0.7)
ax.text(-CELL * 0.95, N * CELL / 2, "Angle A",
        color="white", fontsize=10, ha="center", va="center", alpha=0.7,
        rotation=90)

# ── Legend ────────────────────────────────────────────────────────────────────
legend_handles = [
    Line2D([0], [0], color=col, lw=lw, label=lbl)
    for lbl, _, col, lw, _ in METHODS
] + [
    Line2D([0], [0], color="#aaaaaa", lw=1.0, alpha=0.6,
           linestyle=(0, (2, 1.5)), label="Input angles A & B"),
]

ax.legend(
    handles=legend_handles,
    loc="upper left",
    bbox_to_anchor=(1.01, 1.0),
    framealpha=0.15,
    facecolor="#0d1117",
    edgecolor="#444",
    labelcolor="white",
    fontsize=9,
)

ax.set_title(
    "Averaging two line orientations — naïve vs circular mean\n"
    "Dashed grey = inputs  ·  coloured = result",
    color="white", fontsize=11, fontweight="bold", pad=14,
)

plt.tight_layout()
out = "compare_averaging_methods.png"
fig.savefig(out, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
print(f"Saved {out}")
