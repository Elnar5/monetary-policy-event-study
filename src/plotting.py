"""Phase 7: one shared figure style, so every chart in results/figures/ reads as one system.

Design rules (from the project's data-viz guidance):
* Colour has one job each: BLUE = FOMC / high-VIX, ORANGE = low-VIX, GREY = context
  (placebo distribution, robustness variants). Blue + orange passed the colour-blindness
  validator on white (protan/deutan/tritan separation dE >= 26). Orange is only 2.88:1
  against white, so every orange mark carries a direct text label (relief rule).
* Thin marks (2px lines, >= 8px dots), CI bands as a 10% wash, solid hairline grid,
  dashed grey reference lines that carry their own name and number.
* Text is never coloured: identity comes from the coloured mark next to it.
* One y-axis per panel; different units get separate panels (never a dual axis).
* Titles state the finding; subtitles give N and method.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only, no window
import matplotlib.pyplot as plt  # noqa: E402

BLUE = "#257de0"
ORANGE = "#f47230"
GREY = "#9c9c9c"          # de-emphasis marks
GREY_LIGHT = "#e7e7e7"    # gridlines, MDD zone
INK = "#191919"           # primary text
INK_2 = "#666666"         # secondary text: axes, subtitles, reference lines
AXIS = "#c2c2c2"          # baseline / spines
SURFACE = "#ffffff"
DPI = 200


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.labelcolor": INK_2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GREY_LIGHT,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "text.color": INK,
        "lines.linewidth": 2,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "legend.frameon": False,
        "legend.fontsize": 9,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "savefig.dpi": DPI,
    })


def headline(fig, title: str, subtitle: str) -> None:
    """Figure-level title (the finding) and subtitle (N and method), left-aligned."""
    fig.text(0.01, 0.985, title, ha="left", va="top", fontsize=13, fontweight="semibold", color=INK)
    fig.text(0.01, 0.935, subtitle, ha="left", va="top", fontsize=9.5, color=INK_2)


def ref_line(ax, value: float, label: str, orientation: str = "v", where: float = 0.98,
             side: str = "right") -> None:
    """Dashed grey reference line that carries its own name and number.
    side: which side of a vertical line the label sits on ("right" or "left")."""
    kw = dict(color=INK_2, linewidth=1.2, linestyle=(0, (6, 4)), zorder=1)
    if orientation == "v":
        ax.axvline(value, **kw)
        txt = f" {label}" if side == "right" else f"{label} "
        ax.text(value, where, txt, transform=ax.get_xaxis_transform(), ha="left" if side == "right" else "right",
                va="top", fontsize=8.5, color=INK_2)
    else:
        ax.axhline(value, **kw)
        ax.text(where, value, f"{label} ", transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                fontsize=8.5, color=INK_2)


def dot_whisker(ax, y: float, est: float, lo: float, hi: float, color: str, size: float = 8) -> None:
    """Point estimate with a horizontal 95% CI; the dot carries a 2px surface ring."""
    ax.plot([lo, hi], [y, y], color=color, linewidth=2, solid_capstyle="round", zorder=3)
    ax.plot([est], [y], marker="o", markersize=size, color=color, markeredgecolor=SURFACE,
            markeredgewidth=2, zorder=4)


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
