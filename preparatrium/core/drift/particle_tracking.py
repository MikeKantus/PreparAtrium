"""Fine particle-tracking drift alignment.

The user picks one or more points on a reference frame (particles assumed static);
each point is tracked through the stack by local template matching over its
influence area, and the mean of the per-point motions becomes the drift that is
subtracted from every frame. Same (dy, dx) cumulative convention as drift_tools.
"""
import numpy as np


from preparatrium.core.drift.canvas import align_with_auto_canvas, crop_to_union_area
from preparatrium.core.drift.template_matching import match_template_in_window


def track_patch(frames, point, radius, ref_frame=0, search_radius=15, min_score=0.5):
    """Track one point by matching a square patch (half-side `radius` px) centered on
    `point` at `ref_frame`, with subpixel refinement. The search window follows the
    last valid position. Returns pos (T, 2) in (y, x) with NaN when lost, and scores (T,).
    """
    frames = np.asarray(frames, dtype=np.float32)
    T, H, W = frames.shape
    cy, cx = int(round(point[0])), int(round(point[1]))
    r = int(max(2, radius))
    ref_y0, ref_x0 = max(cy - r, 0), max(cx - r, 0)
    y1, x1 = min(cy + r + 1, H), min(cx + r + 1, W)
    template = frames[ref_frame, ref_y0:y1, ref_x0:x1]
    pos = np.full((T, 2), np.nan)
    scores = np.full(T, np.nan)
    pos[ref_frame] = (float(cy), float(cx))
    scores[ref_frame] = 1.0
    last = pos[ref_frame]
    for f in range(T):
        if f == ref_frame:
            continue
        exp_dy = float(last[0] - cy)
        exp_dx = float(last[1] - cx)
        dy, dx, max_val = match_template_in_window(
            frames[f], template, ref_y0, ref_x0,
            exp_dy=exp_dy, exp_dx=exp_dx, search_radius=search_radius)
        scores[f] = max_val
        if max_val >= min_score:
            pos[f] = (cy + dy, cx + dx)
            last = pos[f]
    return pos, scores


def track_points(frames, points, radii, **kwargs):
    """Track several points; points/radii are equal-length sequences. Returns
    positions (K, T, 2) and scores (K, T)."""
    frames = np.asarray(frames, dtype=np.float32)
    K = len(points)
    T = len(frames)
    pos = np.full((K, T, 2), np.nan)
    scores = np.full((K, T), np.nan)
    for k, (p, r) in enumerate(zip(points, radii)):
        pos[k], scores[k] = track_patch(frames, p, r, **kwargs)
    return pos, scores


def points_to_drift(positions, scores=None, min_score=0.5):
    """Cumulative mean drift (T, 2) in (dy, dx) from per-point positions, plus a
    per-frame confidence = fraction of points with a valid consecutive step.
    Missing steps keep the last drift (no jump)."""
    pos = np.asarray(positions, dtype=float)
    K, T, _ = pos.shape
    step = np.diff(pos, axis=1)
    valid = np.isfinite(step).all(axis=2)
    if scores is not None:
        valid &= (np.asarray(scores)[:, 1:] >= min_score) & (np.asarray(scores)[:, :-1] >= min_score)
    drift = np.zeros((T, 2))
    conf = np.zeros(T)
    for f in range(1, T):
        v = valid[:, f - 1]
        if v.any():
            drift[f] = drift[f - 1] + step[v, f - 1].mean(axis=0)
            conf[f] = float(v.mean())
        else:
            drift[f] = drift[f - 1]
    return drift, conf


def particle_drift_alignment(frames, points, radii, ref_frame=0, search_radius=15,
                             min_score=0.5):
    """Full fine particle-tracking alignment: track the user points, average their
    motion into a drift, and align the stack. Returns (aligned, masks, drifts, conf),
    the same tuple shape as DriftPipeline.run_tm_global."""
    frames = np.asarray(frames)
    pos, scores = track_points(frames, points, radii, ref_frame=ref_frame,
                               search_radius=search_radius, min_score=min_score)
    drift, conf = points_to_drift(pos, scores, min_score=min_score)
    aligned, masks = align_with_auto_canvas(frames, drift)
    aligned, masks = crop_to_union_area(aligned, masks)
    return aligned, masks, drift, conf
