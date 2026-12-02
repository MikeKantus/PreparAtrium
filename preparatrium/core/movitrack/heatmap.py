"""MoviTrack residence heatmap and panoramic (mean) image.

Moved from gui/movitrack_window.py during the reorganization (code unchanged).
"""
import numpy as np

from preparatrium.core.movitrack.masks import sample_mask_otsu


def residence_map(stack, custom_mask, static_mask, masked):
    """Fraction of frames in which each pixel belongs to an object. `static_mask` is called only when needed."""
    if masked and custom_mask is not None:
        # The per-frame masks are the segmentation: residence = fraction of frames covered.
        residence = custom_mask.mean(axis=0).astype(np.float32)
    else:
        mask = static_mask() if masked else None
        segs = []
        for f in stack:
            src = f * mask if masked else f
            seg = (sample_mask_otsu(src) > 0).astype(np.float32)
            if masked:
                seg[mask == 0] = 0
            segs.append(seg)
        residence = np.mean(segs, axis=0)
    return residence


def panorama(stack, custom_mask, static_mask, masked):
    pano = np.mean(stack, axis=0).astype(np.uint8)
    if masked:
        region = (custom_mask.any(axis=0) if custom_mask is not None
                  else static_mask() > 0)
        pano = np.where(region, pano, 0)
    return pano
