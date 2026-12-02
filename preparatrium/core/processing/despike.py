"""Outlier (spike) removal of one frame.

Moved unchanged from preparatrium.core.afm_filters during the reorganization.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from preparatrium.core.processing.median import median_filter


def despike_outliers(img, k_sigma=3.0, neigh=3, line_thresh=6.0):
    
    arr = np.asarray(img, dtype=float)
    h, w = arr.shape
    out = arr.copy()

    # ---------------------------------------------------------
    # 1. DETECTION OF SPIKE LINES (horizontal)
    # ---------------------------------------------------------
    line_std = np.std(arr, axis=1)
    med_std = np.median(line_std)
    bad_lines = line_std > (line_thresh * med_std)

    mask_line = np.zeros_like(arr, dtype=bool)

    for y in np.where(bad_lines)[0]:
        mask_line[y, :] = True
        # replacement: mean of the valid neighbouring lines
        if 1 <= y < h-1:
            out[y, :] = 0.5 * (arr[y-1, :] + arr[y+1, :])
        elif y == 0:
            out[y, :] = arr[1, :]
        else:
            out[y, :] = arr[h-2, :]

    # ---------------------------------------------------------
    # 2. DETECTION OF SPIKE PIXELS (impulsive)
    # ---------------------------------------------------------
    win = 2 * neigh + 1
    local_med = median_filter(out, size=win)

    sq = (out - local_med)**2
    local_std = np.sqrt(gaussian_filter(sq, sigma=max(1, neigh/2)))
    local_std[local_std == 0] = 1e-12

    diff = np.abs(out - local_med)
    mask_pix = diff > (k_sigma * local_std)

    # ---------------------------------------------------------
    # 3. REPLACEMENT OF SPIKE PIXELS
    # ---------------------------------------------------------
    out[mask_pix] = local_med[mask_pix]

    return out, mask_pix, mask_line
