import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import pytest
from scipy.ndimage import shift as nd_shift

from preparatrium.core.drift.particle_tracking import (
    particle_drift_alignment,
    points_to_drift,
    track_patch,
    track_points,
)

T, H, W = 15, 96, 96
DY, DX = 0.4, -0.25
POINTS = [(30, 30), (60, 65)]


def _base(seed=3):
    rng = np.random.default_rng(seed)
    base = rng.normal(0.0, 0.2, size=(H, W))
    base = nd_shift(base, (0, 0), order=1)
    from scipy.ndimage import gaussian_filter
    base = gaussian_filter(base, 1.0)
    for (py, px) in POINTS:
        yy, xx = np.mgrid[:H, :W]
        base += 5.0 * np.exp(-(((yy - py) ** 2 + (xx - px) ** 2) / (2 * 6.0 ** 2)))
    return base.astype(np.float32)


def _make_stack():
    base = _base()
    frames = np.stack([nd_shift(base, (DY * f, DX * f), order=1, mode="nearest")
                       for f in range(T)])
    return base, frames


def test_track_patch_recovers_known_drift():
    _, frames = _make_stack()
    pos, scores = track_patch(frames, POINTS[0], radius=12, search_radius=15, min_score=0.5)
    assert pos.shape == (T, 2)
    assert np.isfinite(pos).all()
    assert scores.min() > 0.5
    true = np.array([[DY * f, DX * f] for f in range(T)])
    err = np.abs((pos - np.array(POINTS[0])) - true)
    assert err.max() < 0.8


def test_points_to_drift_mean_and_conf():
    _, frames = _make_stack()
    pos, scores = track_points(frames, POINTS, [12, 12], search_radius=15, min_score=0.5)
    drift, conf = points_to_drift(pos, scores, min_score=0.5)
    assert drift.shape == (T, 2)
    assert np.allclose(drift[0], 0.0)
    assert drift[-1] == pytest.approx([DY * (T - 1), DX * (T - 1)], abs=0.8)
    assert conf[1:].min() == 1.0


def test_points_to_drift_survives_one_lost_point():
    _, frames = _make_stack()
    frames = frames.copy()
    yy, xx = np.mgrid[:H, :W]
    disk = np.exp(-(((yy - POINTS[0][0]) ** 2 + (xx - POINTS[0][1]) ** 2) / (2 * 6.0 ** 2))) > 0.3
    for f in (5, 6, 7):
        frames[f] = frames[f].copy()
        frames[f][disk] = 0.0
    pos, scores = track_points(frames, POINTS, [12, 12], search_radius=15, min_score=0.7)
    assert np.isnan(pos[0, 5:8]).all()
    assert np.isfinite(pos[1, 5:8]).all()
    drift, conf = points_to_drift(pos, scores, min_score=0.7)
    assert conf[5:8].mean() == pytest.approx(0.5)
    assert drift[-1] == pytest.approx([DY * (T - 1), DX * (T - 1)], abs=1.0)


def test_particle_drift_alignment_removes_drift():
    from preparatrium.core.drift.canvas import compute_optimal_canvas
    base, frames = _make_stack()
    aligned, masks, drift, conf = particle_drift_alignment(
        frames, POINTS, [12, 12], search_radius=15, min_score=0.5)
    assert aligned.shape[0] == T
    assert drift[-1] == pytest.approx([DY * (T - 1), DX * (T - 1)], abs=0.8)
    _, _, top, left = compute_optimal_canvas(frames, drift)
    aligned_last = aligned[-1][top:top + H, left:left + W]
    err_last_raw = np.mean((frames[-1] - base) ** 2)
    err_last_aligned = np.mean((aligned_last - base) ** 2)
    assert err_last_aligned < err_last_raw * 0.5
