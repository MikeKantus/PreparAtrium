"""MoviTrack frame conversion and calibration: uint8 stack, Z range and XY pixel size from metadata.

Moved from gui/movitrack_window.py and gui/movitrack_mask_editor.py (_display_range) during the reorganization (code unchanged).
"""
import numpy as np

from preparatrium.core.movitrack.particle_vectors import SkeletonDetectionParams


def to_uint8(stack, lo=None, hi=None):
    arr = np.asarray(stack)
    if lo is None or hi is None or not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
        if arr.dtype == np.uint8:
            return arr
        lo, hi = np.nanmin(arr), np.nanmax(arr)
    arr = np.nan_to_num(arr.astype(np.float32), nan=lo)
    return (np.clip((arr - lo) / ((hi - lo) or 1.0), 0, 1) * 255.0).astype(np.uint8)


def meta_z_range(meta):
    """Z display range (nm) chosen in AFM Loader, or (None, None)."""
    try:
        return float(meta.get("z_display_min_nm")), float(meta.get("z_display_max_nm"))
    except (TypeError, ValueError, AttributeError):
        return None, None


def skeleton_params_from_meta(meta):
    if not isinstance(meta, dict):
        raise ValueError("metadata must be an object")
    value = meta.get("particle_skeleton_params")
    if value is None:
        return SkeletonDetectionParams()
    if not isinstance(value, dict):
        raise ValueError("skeleton parameters must be an object")
    length = value.get("min_length_px")
    width = value.get("min_width_px")
    branching = value.get("allow_branching")
    if (type(length) is not int or not 1 <= length <= 5000 or
            type(width) is not int or not 1 <= width <= 200 or type(branching) is not bool):
        raise ValueError("invalid skeleton detection parameters")
    return SkeletonDetectionParams(length, width, branching)


def pixel_size_nm(meta, shape):
    """Return (px_x_nm, px_y_nm) from metadata, or None if not calibrated."""
    meta = meta or {}
    H, W = shape
    base = meta.get("pixel_size_nm") or meta.get("pixel_size") or meta.get("pixel_size_x")
    px_x = float(base) if base else None
    px_y = float(base) if base else None
    # Scan range / original pixel count; the current stack may have been cropped by drift correction.
    if meta.get("x_range_nm") and meta.get("x_pixels"):
        px_x = float(meta["x_range_nm"]) / float(meta["x_pixels"])
    if meta.get("y_range_nm") and meta.get("y_pixels"):
        px_y = float(meta["y_range_nm"]) / float(meta["y_pixels"])
    if px_x is None and meta.get("x_range_nm"):
        px_x = float(meta["x_range_nm"]) / W
    if px_y is None and meta.get("y_range_nm"):
        px_y = float(meta["y_range_nm"]) / H
    if px_x is None or px_y is None:
        return None
    return px_x, px_y


def display_range(img):
    lo, hi = np.nanpercentile(img, (1, 99))
    return lo, (hi if hi > lo else lo + 1.0)
