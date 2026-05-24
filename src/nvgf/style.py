"""Matplotlib styling and a shared color palette for nvgf figures."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

PALETTE: dict[str, str] = {
    "markovian": "#1f77b4",
    "non_markovian": "#d62728",
    "accent": "#2ca02c",
    "baseline": "#7f7f7f",
}


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "figure.figsize": (5.5, 3.5),
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "lines.linewidth": 1.6,
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "legend.fontsize": 9,
            "legend.frameon": False,
        }
    )


def save_figure(fig: plt.Figure, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    return path
