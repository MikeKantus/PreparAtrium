"""Optical-flow drift result handling: crop to the union of valid pixels, rescale to 0-255.

Moved from gui/drift_panel.py DriftWindow.finish_optical_flow (code unchanged). The optical-flow
method has no button any more, so this is currently unreachable; the 0-255 rescale is bug B01.
"""
import numpy as np


def crop_to_mask_union(frames, masks):
    """Crop frames and masks to the bounding box of pixels valid in any frame."""
    mask_union = np.max(masks, axis=0)
    ys, xs = np.where(mask_union > 0)
    if len(ys) > 0 and len(xs) > 0:
        ymin, ymax = ys.min(), ys.max()
        xmin, xmax = xs.min(), xs.max()
        frames = frames[:, ymin:ymax+1, xmin:xmax+1]
        masks = masks[:, ymin:ymax+1, xmin:xmax+1]
    return frames, masks


def rescale_to_uint8(frames):
    """Min/max rescale of the whole stack to uint8 (heights in nm are lost, B01); C-contiguous."""
    arr = np.asarray(frames)
    if arr.dtype != np.uint8:
        a = arr.astype(np.float32)
        a = a - np.nanmin(a)
        rng = np.nanmax(a)
        if rng == 0 or np.isnan(rng):
            rng = 1.0
        arr = (a / rng * 255.0).astype(np.uint8)
    if not arr.flags['C_CONTIGUOUS']:
        arr = np.ascontiguousarray(arr)
    return arr
