import matplotlib.pyplot as plt
from cycler import cycler

# widths for typical paper layouts (inches)
COL_W = 3.5      # single column (IEEE)
FULL_W = 7.16    # full page width (IEEE two-column)

plt.rcParams.update({
    # fonts: serif, matching LaTeX documents
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,

    # lines and markers
    "lines.linewidth": 1.2,
    "lines.markersize": 4,

    # axes
    "axes.linewidth": 0.7,
    "axes.grid": True,
    "grid.linewidth": 0.4,
    "grid.alpha": 0.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.prop_cycle": cycler(color=["#0072B2", "#D55E00", "#009E73", "#CC79A7",
                                     "#E69F00", "#56B4E9", "#000000"]),

    # ticks
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,

    # legend
    "legend.frameon": False,

    # figure and saving
    "figure.figsize": (COL_W, 0.75 * COL_W),
    "figure.dpi": 150,                  # on-screen size in the notebook
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "savefig.format": "pdf",            # vector output for papers
})