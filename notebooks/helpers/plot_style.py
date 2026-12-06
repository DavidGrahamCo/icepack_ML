# One shared look for every official figure (help from claude)
# Import in any notebook:  from helpers.plot_style import *  then call set_style() 
import matplotlib.pyplot as plt
from pathlib import Path

SITES = ["centralarctic", "coastalcanada", "sibchuk", "barents", "ross"]
SITE_LABELS = {"centralarctic": "Central Arctic", "coastalcanada": "Fram Strait",
               "sibchuk": "Sib-Chuk", "barents": "Barents", "ross": "Ross (Antarctic)"}
SITE_COLORS = {"centralarctic": "#0072B2", "coastalcanada": "#009E73",     # Okabe-Ito, colorblind safe
               "sibchuk": "#E69F00", "barents": "#D52300", "ross": "#CC79A7"}

LOSS_LABELS = {"GAUSS": "Gaussian NLL", "MSE": "MSE"}
KSNO_UNITS = r"(W m$^{-1}$ K$^{-1}$)"
KSNO_RANGE = (0.14, 0.43)

FULL = (4.5, 3.0)   # full slide width
HALF = (3.0, 2.5)   # one beamer column
WIDE = (6.5, 2.8)   # two panels side by side


def set_style():
    plt.rcParams.update({
        "figure.figsize": FULL,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,              # text stays editable in the pdf
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "lines.linewidth": 1.6,
        "lines.markersize": 4,
    })


def save(fig, name, fig_dir):
    # pdf for slides/thesis, png for quick looks
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{name}.pdf")
    fig.savefig(fig_dir / f"{name}.png")