"""Display scaling of a height frame to 8-bit for the drift panel previews and exports.

Moved from gui/drift_panel.py DriftWindow._raw_frame (code unchanged). Uses the Z display range of the
metadata when valid, otherwise the 0.5-99.5 percentiles of the frame; invalid (padding) pixels are 0.
"""
import numpy as np


def display_uint8(frame, meta, valid_mask=None):
    arr = np.asarray(frame, dtype=float)
    if arr.ndim != 2:
        raise ValueError("Frame must be 2D grayscale")

    finite = np.isfinite(arr)
    metadata = meta or {}
    display_min = metadata.get("z_display_min_nm")
    display_max = metadata.get("z_display_max_nm")
    try:
        low = float(display_min)
        high = float(display_max)
        use_global_z_scale = np.isfinite(low) and np.isfinite(high) and high > low
    except (TypeError, ValueError):
        use_global_z_scale = False
    if not use_global_z_scale and finite.any():
        low, high = np.percentile(arr[finite], [0.5, 99.5])
        if high <= low:
            low, high = float(np.min(arr[finite])), float(np.max(arr[finite]))
    elif not use_global_z_scale:
        low, high = 0.0, 1.0
    if high <= low:
        high = low + 1.0

    image = np.nan_to_num(arr, nan=low, posinf=high, neginf=low)
    image = np.clip((image - low) * 255.0 / (high - low), 0, 255).astype(np.uint8)

    if valid_mask is not None:
        valid = np.asarray(valid_mask, dtype=bool)
        if valid.shape == image.shape:
            image[~valid] = 0
    return image
