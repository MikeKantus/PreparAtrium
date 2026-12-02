"""Z display range of a stack (auto grayscale max, median and max height, display min/max).

Moved from gui/afm_loader.py during the reorganization (code unchanged).
"""
import numpy as np


def grayscale_metadata(stack):
    """Values the loader stores in its metadata, or None when no frame has finite values."""
    # Zmax per frame
    zmax_list = []
    for frame in stack:
        finite = np.isfinite(frame)
        if finite.any():
            zmax_list.append(np.max(frame[finite]))

    if not zmax_list:
        return None

    # Current value used as auto-grayscale
    grayscale_auto = float(np.median(zmax_list))

    # New: global median of the stack
    finite_all = np.isfinite(stack)
    if finite_all.any():
        median_height = float(np.median(stack[finite_all]))
    else:
        median_height = 0.0

    # New: global maximum of the stack
    max_height = float(np.max(stack[finite_all])) if finite_all.any() else 0.0

    # Save in metadata
    z_meta = {}
    z_meta["z_auto_display_max_nm"] = grayscale_auto
    z_meta["z_median_height_nm"] = median_height
    z_meta["z_max_height_nm"] = max_height

    # The displayed range must always match what the field shows
    stack_min = float(np.min(stack[finite_all])) if finite_all.any() else 0.0
    z_meta["z_display_min_nm"] = stack_min
    z_meta["z_display_max_nm"] = max_height
    return z_meta
