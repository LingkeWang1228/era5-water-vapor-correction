"""Paper-ready map of the 98 primary radiosonde–GNSS validation pairs."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
DESIGN = HERE / "igra_ngl_validation_design"
PAIRS = DESIGN / "radiosonde_ngl_one_primary_gnss_per_radiosonde.csv"
OUT = DESIGN / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------
# Global publication style
# ---------------------------------------------------------------------
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.linewidth": 1.1,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "legend.fontsize": 12,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

# ---------------------------------------------------------------------
# Read validation pairs
# ---------------------------------------------------------------------
d = pd.read_csv(
    PAIRS,
    dtype={"gnss": str, "radiosonde": str},
)
d = d.sort_values(
    ["radiosonde_source", "radiosonde"]
).reset_index(drop=True)

# ---------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------
fig = plt.figure(figsize=(11.5, 8.0), facecolor="white")

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from cartopy.mpl.gridliner import LATITUDE_FORMATTER, LONGITUDE_FORMATTER

    ax = fig.add_subplot(
        1,
        1,
        1,
        projection=ccrs.PlateCarree(),
    )

    ax.set_extent(
        [-12, 59, 34, 69],
        crs=ccrs.PlateCarree(),
    )

    ax.add_feature(
        cfeature.LAND,
        facecolor="#f3f3f3",
        zorder=0,
    )
    ax.add_feature(
        cfeature.OCEAN,
        facecolor="#e7f2f8",
        zorder=0,
    )
    ax.add_feature(
        cfeature.COASTLINE,
        linewidth=0.85,
        edgecolor="#444444",
        zorder=2,
    )
    ax.add_feature(
        cfeature.BORDERS,
        linewidth=0.50,
        edgecolor="#777777",
        zorder=2,
    )

    gl = ax.gridlines(
        draw_labels=True,
        linewidth=0.55,
        color="#777777",
        alpha=0.55,
        linestyle="--",
        x_inline=False,
        y_inline=False,
    )
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {
        "size": 13,
        "weight": "bold",
        "family": "DejaVu Sans",
    }
    gl.ylabel_style = {
        "size": 13,
        "weight": "bold",
        "family": "DejaVu Sans",
    }
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER

    transform = ccrs.PlateCarree()

except Exception:
    ax = fig.add_subplot(1, 1, 1)
    ax.set_xlim(-12, 59)
    ax.set_ylim(34, 69)

    ax.set_xlabel(
        "Longitude (°)",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_ylabel(
        "Latitude (°)",
        fontsize=14,
        fontweight="bold",
    )

    ax.grid(
        True,
        linestyle="--",
        linewidth=0.55,
        alpha=0.50,
    )

    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight("bold")
        label.set_fontfamily("DejaVu Sans")

    transform = ax.transData

# ---------------------------------------------------------------------
# GNSS stations
# ---------------------------------------------------------------------
gnss = (
    d.sort_values("distance_km")
    .drop_duplicates("gnss")
)

ax.scatter(
    gnss.gnss_lon,
    gnss.gnss_lat,
    s=42,
    marker="o",
    facecolor="#1769aa",
    edgecolor="white",
    linewidth=0.85,
    transform=transform,
    zorder=6,
)

# ---------------------------------------------------------------------
# Radiosonde stations
# All radiosonde sources are displayed using the same symbol and color.
# ---------------------------------------------------------------------
radiosonde = (
    d.sort_values("distance_km")
    .drop_duplicates(["radiosonde_source", "radiosonde"])
)

ax.scatter(
    radiosonde.radiosonde_lon,
    radiosonde.radiosonde_lat,
    s=52,
    marker="^",
    facecolor="#d73027",
    edgecolor="black",
    linewidth=0.65,
    transform=transform,
    zorder=5,
)

# ---------------------------------------------------------------------
# Legend
# ---------------------------------------------------------------------
handles = [
    Line2D(
        [0],
        [0],
        marker="o",
        color="none",
        markerfacecolor="#1769aa",
        markeredgecolor="white",
        markeredgewidth=0.8,
        markersize=8,
        label="GNSS station",
    ),
    Line2D(
        [0],
        [0],
        marker="^",
        color="none",
        markerfacecolor="#d73027",
        markeredgecolor="black",
        markeredgewidth=0.8,
        markersize=8,
        label="Radiosonde station",
    ),
]

legend = ax.legend(
    handles=handles,
    loc="lower right",
    frameon=True,
    framealpha=0.96,
    facecolor="white",
    edgecolor="#444444",
    fontsize=12,
    ncol=1,
    borderpad=0.8,
    labelspacing=0.55,
    handlelength=1.6,
)

for legend_text in legend.get_texts():
    legend_text.set_fontweight("bold")
    legend_text.set_fontfamily("DejaVu Sans")

# No title or subtitle, as requested.

fig.subplots_adjust(
    left=0.075,
    right=0.985,
    bottom=0.085,
    top=0.985,
)

# ---------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------
png = OUT / "Figure_primary98_gnss_radiosonde_stations.png"
pdf = OUT / "Figure_primary98_gnss_radiosonde_stations.pdf"

fig.savefig(
    png,
    dpi=600,
    bbox_inches="tight",
    facecolor="white",
)
fig.savefig(
    pdf,
    bbox_inches="tight",
    facecolor="white",
)

plt.close(fig)

table_file = OUT / "Table_primary98_radiosonde_gnss_pairs.csv"
d.to_csv(table_file, index=False)

print(f"SAVED {png}")
print(f"SAVED {pdf}")
print(f"SAVED {table_file}")
print(
    f"pairs={len(d)} "
    f"unique_gnss={d.gnss.nunique()} "
    f"igra={(d.radiosonde_source == 'igra').sum()} "
    f"uow={(d.radiosonde_source == 'uow').sum()}"
)
