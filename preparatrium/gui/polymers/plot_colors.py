"""Per-segment colours for the polymer tracker plots.

Moved from preparatrium/gui/polymers/polymer_tracker_dialog.py during the reorganization (code unchanged).
"""


def plt_colors(K):
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap("tab10" if K <= 10 else "hsv")
    return [cmap(k % 10 if K <= 10 else k / max(1, K - 1)) for k in range(K)]
