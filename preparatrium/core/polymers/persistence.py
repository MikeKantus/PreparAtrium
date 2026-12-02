"""Persistence length and shape statistics of a centerline.

Moved unchanged from preparatrium.core.polymer_tools during the reorganization.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import curve_fit


def _resample_physical(centerline_px, px_x, px_y, n_min=8):
    """Smoothed centerline in physical units resampled at uniform arc spacing.

    Returns (xy (N, 2) in x, y order, ds) or (None, None) if too short.
    """
    pts = np.asarray(centerline_px, float)
    if len(pts) < 3:
        return None, None
    xy = np.column_stack([pts[:, 1] * px_x, pts[:, 0] * px_y])
    seg = np.hypot(*np.diff(xy, axis=0).T)
    s = np.r_[0.0, np.cumsum(seg)]
    total = s[-1]
    if total <= 0:
        return None, None
    ds = min(2.0 * 0.5 * (px_x + px_y), total / n_min)
    n = int(total / ds) + 1
    if n < n_min:
        return None, None
    s_new = np.linspace(0, total, n)
    xy_r = np.column_stack([np.interp(s_new, s, xy[:, 0]), np.interp(s_new, s, xy[:, 1])])
    xy_r = gaussian_filter1d(xy_r, sigma=1.5, axis=0, mode="nearest")
    return xy_r, total / (n - 1)


def _fit_persistence(theta, ds):
    """Fit <cos(theta(s) - theta(s+L))> = exp(-L / Lp) (2D worm-like chain)."""
    n = len(theta)
    max_k = max(3, n // 2)
    ks = np.arange(1, max_k)
    C = np.array([np.mean(np.cos(theta[:-k] - theta[k:])) for k in ks])
    s = ks * ds
    try:
        popt, _ = curve_fit(lambda x, Lp: np.exp(-x / Lp), s, C,
                            p0=[max(s[-1], ds)], bounds=(ds * 1e-2, ds * 1e6))
        return float(popt[0])
    except Exception:
        return np.nan


def persistence_stats(centerline_px, px_x=1.0, px_y=1.0):
    """Shape statistics of one centerline, in the units of px_x / px_y.

    Lp         persistence length from the tangent correlation of the whole chain
    Lp_min/max min and max of the local Lp over sliding windows (1/3 of the chain)
    circularity 4*pi*A / P^2 of the polygon closed by joining start and end (0..1)
    end_to_end, tortuosity (contour length / end-to-end distance)
    """
    nan = float("nan")
    out = dict(Lp=nan, Lp_min=nan, Lp_max=nan, circularity=nan,
               end_to_end=nan, tortuosity=nan)
    xy, ds = _resample_physical(centerline_px, px_x, px_y)
    if xy is None:
        return out
    d = np.gradient(xy, axis=0)
    theta = np.arctan2(d[:, 1], d[:, 0])
    n = len(theta)

    out["Lp"] = _fit_persistence(theta, ds)

    n_w = max(10, n // 3)
    if n >= n_w:
        stride = max(1, n_w // 3)
        local = [_fit_persistence(theta[i:i + n_w], ds)
                 for i in range(0, n - n_w + 1, stride)]
        local = [v for v in local if np.isfinite(v)]
        if local:
            out["Lp_min"], out["Lp_max"] = float(min(local)), float(max(local))

    contour = ds * (n - 1)
    chord = float(np.hypot(*(xy[-1] - xy[0])))
    x, y = xy[:, 0], xy[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    perim = contour + chord
    out["circularity"] = float(min(1.0, 4.0 * np.pi * area / perim ** 2)) if perim > 0 else nan
    out["end_to_end"] = chord
    out["tortuosity"] = contour / chord if chord > 0 else nan
    return out


def persistence_length(centerline_px, px_x, px_y):
    return persistence_stats(centerline_px, px_x, px_y)["Lp"]
