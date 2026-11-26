"""Polymer measurements along a centerline: length, height profile, diameter, cross section.

Moved unchanged from preparatrium.core.polymer_tools during the reorganization.
"""
import numpy as np
from scipy.ndimage import map_coordinates

from preparatrium.core.polymers.persistence import persistence_stats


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


# Measurement of one profile item of the MoviTrack mask editor (was MaskEditorDialog._measure)
def measure_item(it, img, px_x, px_y, px_mean, max_width):
    """Fill the measurement fields of a profile item (polymer centerline or cross section) in place."""
    if it["kind"] == "section":
        p0, p1 = it["p0"], it["p1"]
        dist_px, vals, fwhm_px, rel_h = cross_section(img, p0, p1)
        len_px = float(np.hypot(*(np.asarray(p1) - np.asarray(p0)))) or 1.0
        len_nm = float(np.hypot((p1[0] - p0[0]) * px_y, (p1[1] - p0[1]) * px_x))
        k = len_nm / len_px
        it.update(arc=dist_px * k, heights=vals, widths=np.array([fwhm_px * k]),
                  length=len_nm, width=fwhm_px * k, height=rel_h,
                  height_max=float(np.nanmax(vals)))
        return
    cl = it["centerline"]
    diam_px = measure_diameter(img, cl, max_width=max_width)
    heights = sample_along(img, cl)
    step = np.diff(cl, axis=0)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(step[:, 0] * px_y, step[:, 1] * px_x))])
    widths = diam_px * px_mean
    stats = persistence_stats(cl, px_x, px_y)
    Lp = stats["Lp"]

    it.update(
        arc=arc,
        heights=heights,
        widths=widths,
        length=polyline_length(cl, px_x, px_y),
        width=float(np.nanmean(widths)) if np.any(np.isfinite(widths)) else np.nan,
        height=float(np.nanmean(heights)),
        height_max=float(np.nanmax(heights)),
        persistence_length=Lp,
        lp_min=stats["Lp_min"],
        lp_max=stats["Lp_max"],
        circularity=stats["circularity"],
        tortuosity=stats["tortuosity"],
        n_pixels=len(cl)
    )
