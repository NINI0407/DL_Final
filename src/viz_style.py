"""Shared matplotlib styling: one visual system for every figure in the report.

Static figures on a white surface, so the light-mode palette is used throughout
and axis labels stand in for an interactive table view.
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# --- ink and chrome ---
SURFACE = "#ffffff"
INK = "#191919"          # primary text
INK_SOFT = "#666666"     # axis titles, ticks, subtitles
GRID = "#e7e7e7"         # hairline gridlines
AXIS = "#c2c2c2"         # baseline

# --- categorical slots, in fixed order (never cycled) ---
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600",
          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE = SERIES[0]
RED = SERIES[7]

# --- sequential: one hue, light to dark ---
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0e3d7e"]
)

# --- diverging: two hues with a neutral gray midpoint ---
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#0e3d7e", "#338ced", "#efefef", "#ec4647", "#9e1f20"]
)


def apply_style() -> None:
    """Set rcParams once, so every figure shares the same chrome."""
    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "savefig.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK_SOFT,
        "axes.labelsize": 10,
        "axes.titlesize": 13,
        "axes.titlecolor": INK,
        "axes.titleweight": "semibold",
        "axes.titlepad": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK_SOFT,
        "ytick.color": INK_SOFT,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "legend.fontsize": 9,
        "legend.labelcolor": INK_SOFT,
        "font.size": 10,
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    })


def titled(ax, title: str, sub: str = "") -> None:
    """Left-aligned title with a recessive one-line note beneath it."""
    ax.set_title(title, loc="left", pad=24 if sub else 10)
    if sub:
        ax.text(0, 1.015, sub, transform=ax.transAxes,
                fontsize=9, color=INK_SOFT, va="bottom")


def save(fig, path) -> None:
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved {path.name}")
