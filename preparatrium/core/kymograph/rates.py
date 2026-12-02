"""Kymograph rates: slope segments, linear fits, disassembly rate, growth/shrink classification.

Moved from gui/kymo_controller.py (KymoController methods) during the reorganization (code unchanged).
"""
import numpy as np
from scipy import stats


def detect_slope_segments(ys, values, min_len=5, slope_threshold=-0.02):
    if ys is None or values is None or len(ys) < 2:
        return []

    slopes = np.diff(values)
    segments = []
    start = None

    for i in range(len(slopes)):
        if slopes[i] < slope_threshold:
            if start is None:
                start = i
        else:
            if start is not None:
                if i - start >= min_len:
                    segments.append((start, i))
                start = None

    if start is not None and (len(slopes) - start) >= min_len:
        segments.append((start, len(slopes) - 1))

    return segments


def compute_fit_for_segment(ys, values, i0, i1, time_per_frame):
    if ys is None or values is None:
        return None
    if i1 <= i0:
        return None

    t_sel = ys[i0:i1 + 1] * time_per_frame
    v_sel = values[i0:i1 + 1]
    if len(t_sel) < 2:
        return None

    slope, intercept, r, p, stderr = stats.linregress(t_sel, v_sel)
    return slope, intercept, r, p, stderr


def compute_disassembly_rate(frame_indices, lengths_nm, time_per_frame):
    """Fit length versus time and return the rate in nm/s."""
    if frame_indices is None or lengths_nm is None:
        return None
    frame_indices = np.asarray(frame_indices, dtype=float)
    lengths_nm = np.asarray(lengths_nm, dtype=float)
    if frame_indices.size < 2 or frame_indices.shape != lengths_nm.shape:
        return None
    if time_per_frame <= 0:
        return None
    slope, intercept, r, p, stderr = stats.linregress(
        frame_indices * time_per_frame, lengths_nm
    )
    return {
        "rate_nm_s": float(slope),
        "intercept_nm": float(intercept),
        "r_value": float(r),
        "p_value": float(p),
        "stderr_nm_s": float(stderr),
    }


def classify_phase(slope, growth_thr=0.02, shrink_thr=-0.02):
    if slope >= growth_thr:
        return "growth"
    elif slope <= shrink_thr:
        return "catastrophe"
    else:
        return "pause"
