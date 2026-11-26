"""Robust polynomial plane leveling of one frame.

Moved unchanged from preparatrium.core.afm_filters during the reorganization.
"""
import numpy as np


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
