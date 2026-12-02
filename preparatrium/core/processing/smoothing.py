"""Smoothing filters (Gaussian, mean kernel, Savitzky-Golay).

Moved unchanged from preparatrium.core.afm_filters during the reorganization.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter
from scipy.signal import savgol_filter


def smooth_filter(img, method, sigma=1.0, size=5, polyorder=2):
    """Smooth a 2D frame: Gaussian (sigma px), uniform kernel (size px) or separable Savitzky-Golay."""
    arr = np.asarray(img, dtype=float)
    if method == "Gaussian smooth":
        return gaussian_filter(arr, sigma=float(sigma))
    if method == "Kernel (mean) smooth":
        return uniform_filter(arr, size=max(1, int(size)), mode="nearest")
    if method == "Savitzky-Golay smooth":
        window = int(size) | 1  # must be odd
        window = max(window, int(polyorder) + 2 - (int(polyorder) % 2))
        window = min(window, (min(arr.shape) // 2) * 2 - 1)
        if window <= polyorder:
            return arr
        out = savgol_filter(arr, window, int(polyorder), axis=0, mode="nearest")
        return savgol_filter(out, window, int(polyorder), axis=1, mode="nearest")
    return arr
