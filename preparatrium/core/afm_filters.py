"""
core/afm_filters.py

Implementación ligera de filtros AFM orientados a HS-AFM: plane leveling (robusto con iteraciones y opcional RANSAC),
line-by-line leveling, median filter y despike/outlier removal con preview.

Diseñado para ser usado por gui/afm_loader.py
"""

import numpy as np
from scipy.ndimage import median_filter as _median_filter
from scipy.ndimage import gaussian_filter, uniform_filter
from scipy.signal import savgol_filter

# Optional imports
try:
    from sklearn.linear_model import RANSACRegressor
    HAS_SKLEARN = True
except Exception:
    HAS_SKLEARN = False


def plane_fit_subtract(img, order=1, robust=True, iters=3, ransac=False, ransac_iters=200, ransac_thresh=2.0):
    """
    Fit a 2D polynomial surface of given order and subtract it from img.

    Parameters
    ----------
    img : 2D array
    order : int
        Polynomial order (0 = constant, 1 = plane)
    robust : bool
        If True use iterative sigma-clipping to reduce influence of outliers.
    iters : int
        Number of robust iterations when robust=True.
    ransac : bool
        If True and sklearn is available, run RANSAC for robust plane fitting (only for order<=1).
    ransac_iters : int
        Max trials for RANSAC.
    ransac_thresh : float
        Residual threshold for RANSAC.

    Returns
    -------
    out : 2D array
        img - fitted_background
    """
    arr = np.asarray(img, dtype=float)
    h, w = arr.shape
    yy, xx = np.mgrid[0:h, 0:w]
    X_base = _poly_design_matrix(xx, yy, order)

    def fit_least_squares(y_vec, X):
        c, *_ = np.linalg.lstsq(X, y_vec, rcond=None)
        return c

    def build_bg(coeffs, X):
        return (X @ coeffs).reshape(h, w)

    y = arr.ravel()
    X = X_base

    if ransac and HAS_SKLEARN and order <= 1:
        # Use RANSAC against the full set — memory intensive for large images, but robust.
        try:
            model = RANSACRegressor(min_samples=0.5, max_trials=ransac_iters, residual_threshold=ransac_thresh)
            model.fit(X, y)
            inlier_mask = model.inlier_mask_
            coeffs = np.concatenate((model.estimator_.coef_.ravel(), np.atleast_1d(model.estimator_.intercept_))) if hasattr(model, "estimator_") else fit_least_squares(y[inlier_mask], X[inlier_mask])
            bg = build_bg(coeffs, X)
            return arr - bg
        except Exception:
            # fallback to iterative robust fit
            ransac = False

    # Iterative robust fit (sigma clip)
    mask = np.ones_like(y, dtype=bool)
    coeffs = None
    for k in range(max(1, iters)):
        if not mask.any():
            break
        coeffs = fit_least_squares(y[mask], X[mask])
        bg = build_bg(coeffs, X).ravel()
        resid = y - bg
        if not robust or k == iters - 1:
            break
        med = np.nanmedian(resid[mask])
        std = np.nanstd(resid[mask])
        if std == 0 or np.isnan(std):
            break
        mask = np.abs(resid - med) < (2.5 * std)

    if coeffs is None:
        coeffs = fit_least_squares(y, X)
    bg = build_bg(coeffs, X)
    return arr - bg


def _poly_design_matrix(xx, yy, order):
    """Construct design matrix for 2D polynomial fitting (pairwise powers with i+j<=order).
    Returns shape (Npix, ncoeffs).
    """
    h, w = xx.shape
    terms = []
    for i in range(order + 1):
        for j in range(order + 1 - i):
            terms.append((xx ** i) * (yy ** j))
    X = np.column_stack([t.ravel() for t in terms])
    return X


def line_level(img, method='median', fit='offset', clip_sigma=None):
    """
    Line-by-line leveling. Works along rows (assumes fast-scan is horizontal).

    method: 'median' | 'mean' | 'linear'
    fit: 'offset' | 'slope' — whether to subtract only offset or also remove slope per-line
    clip_sigma: optional sigma for clipping outliers before computing per-line stats
    """
    arr = np.asarray(img, dtype=float)
    out = arr.copy()
    h, w = arr.shape
    for i in range(h):
        row = arr[i].copy()
        if clip_sigma is not None:
            med = np.nanmedian(row)
            std = np.nanstd(row)
            keep = np.abs(row - med) < (clip_sigma * std)
            if keep.sum() < 3:
                keep = np.ones_like(keep, dtype=bool)
            vals = row[keep]
        else:
            vals = row
        if method == 'median':
            center = np.nanmedian(vals)
            if fit == 'offset':
                out[i] = row - center
            else:
                # slope: fit a first-order polynomial to row
                x = np.arange(w)
                A = np.vstack([x, np.ones_like(x)]).T
                m, b = np.linalg.lstsq(A, row, rcond=None)[0]
                out[i] = row - (m * x + b)
        elif method == 'mean':
            center = np.nanmean(vals)
            if fit == 'offset':
                out[i] = row - center
            else:
                x = np.arange(w)
                A = np.vstack([x, np.ones_like(x)]).T
                m, b = np.linalg.lstsq(A, row, rcond=None)[0]
                out[i] = row - (m * x + b)
        elif method == 'linear':
            # Fit linear trend (slope + intercept) using least squares
            x = np.arange(w)
            A = np.vstack([x, np.ones_like(x)]).T
            m, b = np.linalg.lstsq(A, row, rcond=None)[0]
            if fit == 'offset':
                out[i] = row - b
            else:
                out[i] = row - (m * x + b)
        else:
            # default median offset
            c = np.nanmedian(vals)
            out[i] = row - c
    return out


def smooth_filter(img, method, sigma=1.0, size=5, polyorder=2):
    """Smooth a 2D frame: Gaussian (sigma px), uniform kernel (size px) or separable Savitzky-Golay."""
    arr = np.asarray(img, dtype=float)
    if method == "Gaussian smooth":
        return gaussian_filter(arr, sigma=float(sigma))
    if method == "Kernel (mean) smooth":
        return uniform_filter(arr, size=max(1, int(size)), mode="nearest")
    if method == "Savitzky-Golay smooth":
        window = int(size) | 1  # must be odd
        window = max(window, int(polyorder) + 2 - (int(polyorder) % 2))
        window = min(window, (min(arr.shape) // 2) * 2 - 1)
        if window <= polyorder:
            return arr
        out = savgol_filter(arr, window, int(polyorder), axis=0, mode="nearest")
        return savgol_filter(out, window, int(polyorder), axis=1, mode="nearest")
    return arr


def median_filter(img, size=3):
    """Wrapper around scipy.ndimage.median_filter that ensures odd sizes and handles NaNs by filling them with local median first."""
    if size % 2 == 0:
        size = max(1, size - 1)
    arr = np.asarray(img, dtype=float)
    # Replace NaNs with local median
    if np.isnan(arr).any():
        nanmask = np.isnan(arr)
        tmp = arr.copy()
        tmp[nanmask] = np.nanmedian(arr[~nanmask]) if (~nanmask).any() else 0
        arr = tmp
    return _median_filter(arr, size=size)


def despike_outliers(img, k_sigma=3.0, neigh=3, line_thresh=6.0):
    
    arr = np.asarray(img, dtype=float)
    h, w = arr.shape
    out = arr.copy()

    # ---------------------------------------------------------
    # 1. DETECCIÓN DE LÍNEAS SPIKE (horizontal)
    # ---------------------------------------------------------
    line_std = np.std(arr, axis=1)
    med_std = np.median(line_std)
    bad_lines = line_std > (line_thresh * med_std)

    mask_line = np.zeros_like(arr, dtype=bool)

    for y in np.where(bad_lines)[0]:
        mask_line[y, :] = True
        # reemplazo: media de líneas vecinas válidas
        if 1 <= y < h-1:
            out[y, :] = 0.5 * (arr[y-1, :] + arr[y+1, :])
        elif y == 0:
            out[y, :] = arr[1, :]
        else:
            out[y, :] = arr[h-2, :]

    # ---------------------------------------------------------
    # 2. DETECCIÓN DE PÍXELES SPIKE (impulsivos)
    # ---------------------------------------------------------
    win = 2 * neigh + 1
    local_med = median_filter(out, size=win)

    sq = (out - local_med)**2
    local_std = np.sqrt(gaussian_filter(sq, sigma=max(1, neigh/2)))
    local_std[local_std == 0] = 1e-12

    diff = np.abs(out - local_med)
    mask_pix = diff > (k_sigma * local_std)

    # ---------------------------------------------------------
    # 3. REEMPLAZO DE PÍXELES SPIKE
    # ---------------------------------------------------------
    out[mask_pix] = local_med[mask_pix]

    return out, mask_pix, mask_line

def apply_to_stack(stack, func, progress_callback=None, **kwargs):
    """
    Apply a 2D->2D function to every frame of a stack and return a new stack.
    progress_callback(i, n) can be provided to update a progress bar.
    """
    arr = np.asarray(stack)
    if arr.ndim != 3:
        raise ValueError("stack must be T x H x W")
    out = np.empty_like(arr, dtype=float)
    n = arr.shape[0]
    for i in range(n):
        out[i] = func(arr[i], **kwargs)
        if progress_callback is not None:
            try:
                progress_callback(i + 1, n)
            except Exception:
                pass
    return out


def remove_lines(frame, y_a, y_b, x_a=None, x_b=None):
    """
    Replace the scan lines (rows) between y_a and y_b (inclusive, any order) by an
    interpolation of the line just above and the line just below. For a single
    line this is the mean of both neighbours. If x_a/x_b are given only that
    column span is modified; otherwise the full line is.
    """
    out = np.array(frame, dtype=np.float32, copy=True)
    H, W = out.shape
    y0, y1 = sorted((int(y_a), int(y_b)))
    y0, y1 = max(0, y0), min(H - 1, y1)
    if x_a is None or x_b is None:
        x0, x1 = 0, W - 1
    else:
        x0, x1 = sorted((int(x_a), int(x_b)))
        x0, x1 = max(0, x0), min(W - 1, x1)
    if y1 < y0 or x1 < x0:
        return out

    has_above, has_below = y0 > 0, y1 < H - 1
    if not has_above and not has_below:
        return out
    sl = slice(x0, x1 + 1)
    above = out[y0 - 1, sl] if has_above else out[y1 + 1, sl]
    below = out[y1 + 1, sl] if has_below else out[y0 - 1, sl]

    n = y1 - y0 + 1
    for k, y in enumerate(range(y0, y1 + 1)):
        t = (k + 1) / (n + 1)
        row = (1 - t) * above + t * below
        # Keep a valid neighbour where the other one is NaN
        row = np.where(np.isnan(row), np.where(np.isnan(above), below, above), row)
        out[y, sl] = row
    return out
