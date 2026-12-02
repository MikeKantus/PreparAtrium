"""Replace a band of scan lines by interpolation.

Moved unchanged from preparatrium.core.afm_filters during the reorganization.
"""
import numpy as np


def remove_lines(frame, y_a, y_b, x_a=None, x_b=None):
    """
    Replace the scan lines (rows) between y_a and y_b (inclusive, any order) by an
    interpolation of the line just above and the line just below. For a single
    line this is the mean of both neighbours. If x_a/x_b are given only that
    column span is modified; otherwise the full line is.
    """
    out = np.array(frame, dtype=np.float32, copy=True)
    H, W = out.shape
    y0, y1 = sorted((int(y_a), int(y_b)))
    y0, y1 = max(0, y0), min(H - 1, y1)
    if x_a is None or x_b is None:
        x0, x1 = 0, W - 1
    else:
        x0, x1 = sorted((int(x_a), int(x_b)))
        x0, x1 = max(0, x0), min(W - 1, x1)
    if y1 < y0 or x1 < x0:
        return out

    has_above, has_below = y0 > 0, y1 < H - 1
    if not has_above and not has_below:
        return out
    sl = slice(x0, x1 + 1)
    above = out[y0 - 1, sl] if has_above else out[y1 + 1, sl]
    below = out[y1 + 1, sl] if has_below else out[y0 - 1, sl]

    n = y1 - y0 + 1
    for k, y in enumerate(range(y0, y1 + 1)):
        t = (k + 1) / (n + 1)
        row = (1 - t) * above + t * below
        # Keep a valid neighbour where the other one is NaN
        row = np.where(np.isnan(row), np.where(np.isnan(above), below, above), row)
        out[y, sl] = row
    return out


def remove_lines_in_frames(base, y_a, y_b, frames):
    """Copy of `base` (float32) with lines y_a..y_b removed in the given frame indices (was in AFMLoaderWidget._apply_remove_lines)."""
    stack = np.array(base, dtype=np.float32, copy=True)
    for i in frames:
        stack[i] = remove_lines(stack[i], y_a, y_b)
    return stack
