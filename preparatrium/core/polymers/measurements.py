"""Polymer measurements along a centerline: length, height profile, diameter, cross section.

Moved unchanged from preparatrium.core.polymer_tools during the reorganization.
"""
import numpy as np
from scipy.ndimage import map_coordinates


def polyline_length(centerline, px_x=1.0, px_y=1.0):
    pts = np.asarray(centerline, dtype=float)
    if len(pts) < 2:
        return 0.0
    d = np.diff(pts, axis=0)
    return float(np.sum(np.hypot(d[:, 0] * px_y, d[:, 1] * px_x)))


def sample_along(image, centerline, order=1):
    pts = np.asarray(centerline, dtype=float)
    return map_coordinates(np.asarray(image, dtype=float), [pts[:, 0], pts[:, 1]],
                           order=order, mode="nearest")


def measure_diameter(image, centerline, max_width=40, n_samples=200):
    """Half-maximum width (px) of the perpendicular profile at every centerline point."""
    pts = np.asarray(centerline, dtype=float)
    N = len(pts)
    diam = np.full(N, np.nan)
    if N < 2:
        return diam
    tang = np.gradient(pts, axis=0)
    s = np.linspace(-max_width / 2.0, max_width / 2.0, n_samples)
    for i in range(N):
        ty, tx = tang[i]
        norm = np.hypot(ty, tx)
        if norm == 0:
            continue
        py, px = -tx / norm, ty / norm
        prof = map_coordinates(image, [pts[i, 0] + py * s, pts[i, 1] + px * s],
                               order=1, mode="nearest")
        vmin, vmax = prof.min(), prof.max()
        if vmax <= vmin:
            continue
        idx = np.where(prof >= vmin + 0.5 * (vmax - vmin))[0]
        if idx.size:
            diam[i] = abs(s[idx[-1]] - s[idx[0]])
    return diam


def cross_section(image, p0, p1, n_samples=None):
    """Height profile along the segment p0->p1 ((y,x) points).

    Returns (distance_px, values, fwhm_px, peak_to_base).
    """
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    length = float(np.hypot(*(p1 - p0)))
    n = n_samples or max(2, int(np.ceil(length)) + 1)
    t = np.linspace(0.0, 1.0, n)
    pts = p0[None, :] + t[:, None] * (p1 - p0)[None, :]
    vals = sample_along(image, pts)
    dist = t * length
    base, peak = float(vals.min()), float(vals.max())
    fwhm = np.nan
    if peak > base:
        idx = np.where(vals >= base + 0.5 * (peak - base))[0]
        fwhm = float(dist[idx[-1]] - dist[idx[0]])
    return dist, vals, fwhm, peak - base
