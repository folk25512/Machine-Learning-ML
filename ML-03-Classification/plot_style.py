## =============================================================
## plot_style.py
## Common colors and graph style used by every plotting file
## =============================================================

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from load_data import BASE_DIR

PLOT_DIR = os.path.join(BASE_DIR, "result_plot")

## one fixed color per class / series (color-blind checked order)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRAY = "#bdbdbd"
BLUES = LinearSegmentedColormap.from_list("blues", ["#f4f8fd", "#257de0", "#0b3f80"])

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#999999", "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "lines.linewidth": 2,
})


def save(file_name):
    os.makedirs(PLOT_DIR, exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, file_name), dpi=130)
    plt.close()


def plot_confusion(ax, cm, class_names, title):
    ## cm = confusion matrix (counts). Color and % = row percent (recall)
    pct = cm / cm.sum(axis=1, keepdims=True) * 100
    ax.imshow(pct, cmap=BLUES, vmin=0, vmax=100)
    ax.set_xticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticks(range(len(class_names)))
    ax.set_yticklabels(class_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, "%d\n%.1f%%" % (cm[i, j], pct[i, j]), ha="center", va="center",
                    fontsize=8, color="white" if pct[i, j] > 55 else "#191919")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)
    ax.grid(False)
