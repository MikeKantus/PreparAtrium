"""Median filter of one frame.

Moved unchanged from preparatrium.core.afm_filters during the reorganization.
"""
import numpy as np
from scipy.ndimage import median_filter as _median_filter


def median_filter(img, size=3):
    """Wrapper around scipy.ndimage.median_filter that ensures odd sizes and handles NaNs by filling them with local median first."""
    if size % 2 == 0:
        size = max(1, size - 1)
    arr = np.asarray(img, dtype=float)
    # Replace NaNs with local median
    if np.isnan(arr).any():
        nanmask = np.isnan(arr)
        tmp = arr.copy()
        tmp[nanmask] = np.nanmedian(arr[~nanmask]) if (~nanmask).any() else 0
        arr = tmp
    return _median_filter(arr, size=size)
