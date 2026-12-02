"""Apply a per-frame function to a stack.

Moved unchanged from preparatrium.core.afm_filters during the reorganization.
"""
import numpy as np


def apply_to_stack(stack, func, progress_callback=None, **kwargs):
    """
    Apply a 2D->2D function to every frame of a stack and return a new stack.
    progress_callback(i, n) can be provided to update a progress bar.
    """
    arr = np.asarray(stack)
    if arr.ndim != 3:
        raise ValueError("stack must be T x H x W")
    out = np.empty_like(arr, dtype=float)
    n = arr.shape[0]
    for i in range(n):
        out[i] = func(arr[i], **kwargs)
        if progress_callback is not None:
            try:
                progress_callback(i + 1, n)
            except Exception:
                pass
    return out
