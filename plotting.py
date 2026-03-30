from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import AutoMinorLocator, MaxNLocator


def style_delay_axis(ax, curves: List[np.ndarray]):
    valid = []
    for arr in curves:
        arr = np.asarray(arr, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size:
            valid.append(arr)
    if valid:
        y = np.concatenate(valid)
        ymin = max(0.0, float(np.min(y)))
        ymax = float(np.max(y))
        spread = max(ymax - ymin, max(5.0, 0.15 * max(ymax, 1.0)))
        margin = 0.08 * spread
        ax.set_ylim(max(0.0, ymin - margin), ymax + margin)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=8))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.grid(True, which="major", alpha=0.3)
    ax.grid(True, which="minor", axis="y", alpha=0.15)


def save_all_plots(prefix="persistent_usernorm"):
    os.makedirs("plots", exist_ok=True)
    fignums = plt.get_fignums()
    print(f"Found {len(fignums)} figures. Saving...")
    for i in fignums:
        fig = plt.figure(i)
        title = fig._suptitle.get_text() if fig._suptitle else f"figure_{i}"
        clean_title = "".join(c if c.isalnum() else "_" for c in title)
        filename = f"plots/{prefix}_{clean_title}.png"
        fig.savefig(filename, dpi=300, bbox_inches="tight")
        print(f"Saved: {filename}")
    plt.close("all")
