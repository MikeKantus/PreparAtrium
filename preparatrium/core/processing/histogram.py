"""Histogram clipping of a whole stack between two percentiles (loader histogram sliders).

Moved from gui/afm_loader.py during the reorganization (code unchanged).
"""
import numpy as np


def histogram_clip_stack(base, lo_pct, hi_pct):
    lo = np.percentile(base, lo_pct)
    hi = np.percentile(base, hi_pct)
    preview_stack = np.clip(base, lo, hi).astype(np.float32)
    return preview_stack
