"""MoviTrack vector field: Farneback optical flow, grid averaging, per-step mean, vector table.

Moved from gui/movitrack_window.py during the reorganization (code unchanged).
"""
import warnings

import cv2
import numpy as np


def motion_vector_grid(flow, n_cols, n_rows, roi=None, mask=None, keep_empty=False):
    """Average the flow in an n_cols x n_rows grid over roi=(x0, y0, x1, y1).

    Returns rows of (x, y, dx, dy) in pixels. Cells without valid pixels are skipped, or kept
    at the cell centre with NaN flow when keep_empty is set (fixed layout across calls).
    """
    H, W = flow.shape[:2]
    x0, y0, x1, y1 = roi if roi else (0, 0, W, H)
    x0, x1 = max(0, x0), min(W, x1)
    y0, y1 = max(0, y0), min(H, y1)
    xe = np.round(np.linspace(x0, x1, n_cols + 1)).astype(int)
    ye = np.round(np.linspace(y0, y1, n_rows + 1)).astype(int)
    vectors = []
    for j in range(n_rows):
        for i in range(n_cols):
            ya, yb, xa, xb = ye[j], ye[j + 1], xe[i], xe[i + 1]
            if yb <= ya or xb <= xa:
                continue
            block = flow[ya:yb, xa:xb]
            if mask is None:
                valid = np.ones(block.shape[:2], dtype=bool)
            else:
                valid = mask[ya:yb, xa:xb] > 0
                if not np.any(valid):
                    if keep_empty:
                        vectors.append(((xa + xb) / 2, (ya + yb) / 2, np.nan, np.nan))
                    continue
            dx = block[..., 0][valid].mean()
            dy = block[..., 1][valid].mean()
            if mask is None or keep_empty:
                cx, cy = (xa + xb) / 2, (ya + yb) / 2
            else:
                my, mx = np.nonzero(valid)
                cx, cy = xa + mx.mean() + 0.5, ya + my.mean() + 0.5
            vectors.append((cx, cy, dx, dy))
    return np.asarray(vectors, dtype=np.float32).reshape(-1, 4)


def farneback(a, b):
    return cv2.calcOpticalFlowFarneback(
        np.ascontiguousarray(a), np.ascontiguousarray(b), None, pyr_scale=0.5, levels=3,
        winsize=21, iterations=5, poly_n=7, poly_sigma=1.5, flags=0)


def mean_step_vectors(per_step):
    """Mean of the per-step grid vectors (consecutive-frame mode); None if no vector is finite."""
    stacked = np.stack(per_step)
    if not np.isfinite(stacked[..., 2:]).any():
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with np.errstate(all="ignore"):
            vectors = np.nanmean(stacked, axis=0)
    vectors[:, :2] = stacked[0, :, :2]
    vectors = vectors[np.isfinite(vectors[:, 2])]
    return vectors


def vector_table(ids, xs, ys, dx, dy, calib):
    """Rows (id, x, y, dx, dy, |v| px, |v| nm, angle deg) as exported; also returns |v| px, |v| nm, angle."""
    mag_px = np.hypot(dx, dy)
    angle = np.degrees(np.arctan2(dy, dx)) % 360.0
    if calib:
        mag_nm = np.hypot(dx * calib[0], dy * calib[1])
    else:
        mag_nm = np.full_like(mag_px, np.nan)
    vector_data = np.column_stack((ids, xs, ys, dx, dy, mag_px, mag_nm, angle))
    return vector_data, mag_px, mag_nm, angle


def mask_labels_at(mask, xs, ys):
    """Connected-component label of `mask` under each vector origin; 0 = none."""
    """Connected-component label (first frame mask) under each vector origin; 0 = none."""
    _, labels = cv2.connectedComponents((np.asarray(mask) > 0).astype(np.uint8))
    xi = np.clip(np.rint(xs).astype(int), 0, labels.shape[1] - 1)
    yi = np.clip(np.rint(ys).astype(int), 0, labels.shape[0] - 1)
    return labels[yi, xi].astype(np.float32)
