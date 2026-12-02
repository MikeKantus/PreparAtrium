"""Line (row) leveling of one frame.

Moved unchanged from preparatrium.core.afm_filters during the reorganization.
"""
import numpy as np


def line_level(img, method='median', fit='offset', clip_sigma=None):
    """
    Line-by-line leveling. Works along rows (assumes fast-scan is horizontal).

    method: 'median' | 'mean' | 'linear'
    fit: 'offset' | 'slope' — whether to subtract only offset or also remove slope per-line
    clip_sigma: optional sigma for clipping outliers before computing per-line stats
    """
    arr = np.asarray(img, dtype=float)
    out = arr.copy()
    h, w = arr.shape
    for i in range(h):
        row = arr[i].copy()
        if clip_sigma is not None:
            med = np.nanmedian(row)
            std = np.nanstd(row)
            keep = np.abs(row - med) < (clip_sigma * std)
            if keep.sum() < 3:
                keep = np.ones_like(keep, dtype=bool)
            vals = row[keep]
        else:
            vals = row
        if method == 'median':
            center = np.nanmedian(vals)
            if fit == 'offset':
                out[i] = row - center
            else:
                # slope: fit a first-order polynomial to row
                x = np.arange(w)
                A = np.vstack([x, np.ones_like(x)]).T
                m, b = np.linalg.lstsq(A, row, rcond=None)[0]
                out[i] = row - (m * x + b)
        elif method == 'mean':
            center = np.nanmean(vals)
            if fit == 'offset':
                out[i] = row - center
            else:
                x = np.arange(w)
                A = np.vstack([x, np.ones_like(x)]).T
                m, b = np.linalg.lstsq(A, row, rcond=None)[0]
                out[i] = row - (m * x + b)
        elif method == 'linear':
            # Fit linear trend (slope + intercept) using least squares
            x = np.arange(w)
            A = np.vstack([x, np.ones_like(x)]).T
            m, b = np.linalg.lstsq(A, row, rcond=None)[0]
            if fit == 'offset':
                out[i] = row - b
            else:
                out[i] = row - (m * x + b)
        else:
            # default median offset
            c = np.nanmedian(vals)
            out[i] = row - c
    return out
