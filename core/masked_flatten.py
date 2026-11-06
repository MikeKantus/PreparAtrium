"""Mask-aware flattening, following the TopoStats / Gwyddion workflow.

TopoStats: tilt removal and row (median) alignment computed on the background only, re-run with the
object mask, then the background is zeroed. Gwyddion: "Plane level", "Polynomial background" and
"Align rows" with "exclude marked region". The model is estimated from background pixels but is
subtracted from the whole frame, so objects stay continuous with their surroundings.
"""
import numpy as np
from scipy import ndimage as ndi

ROW_METHODS = ["Median", "Median + slope", "None"]


def _mad_sigma(x):
    return 1.4826 * float(np.median(np.abs(x - np.median(x))))


def _design(shape, order):
    H, W = shape
    y, x = np.mgrid[:H, :W]
    x = x / max(W - 1, 1) * 2 - 1
    y = y / max(H - 1, 1) * 2 - 1
    terms = [x ** i * y ** j for i in range(order + 1) for j in range(order + 1 - i)]
    return np.stack(terms, axis=-1).reshape(H * W, -1)


def polynomial_background(img, bg, order=1, iters=3, clip=2.5):
    """Robust 2D polynomial fitted on background pixels only; returns the model for the whole frame."""
    A = _design(img.shape, order)
    z = img.ravel()
    valid = (bg & np.isfinite(img)).ravel()
    use = valid.copy()
    coef = np.zeros(A.shape[1])
    for _ in range(iters):
        if use.sum() < A.shape[1] * 4:
            break
        coef = np.linalg.lstsq(A[use], z[use], rcond=None)[0]
        res = z - A @ coef
        s = _mad_sigma(res[use])
        if s <= 0:
            break
        use = valid & (np.abs(res) <= clip * s)
    return (A @ coef).reshape(img.shape)


def _fill_nan(v):
    bad = ~np.isfinite(v)
    if bad.all():
        return np.zeros_like(v)
    if bad.any():
        idx = np.arange(len(v))
        v = v.copy()
        v[bad] = np.interp(idx[bad], idx[~bad], v[~bad])
    return v


def row_model(img, bg, method="Median"):
    """Per-row offset (and optional slope) from background pixels; rows without enough data are interpolated."""
    H, W = img.shape
    x = np.arange(W) - 0.5 * (W - 1)
    offs = np.full(H, np.nan)
    slopes = np.full(H, np.nan)
    for r in range(H):
        ok = bg[r] & np.isfinite(img[r])
        if ok.sum() < max(8, 0.1 * W):
            continue
        if method == "Median + slope":
            p = np.polyfit(x[ok], img[r, ok], 1)
            res = img[r, ok] - np.polyval(p, x[ok])
            s = _mad_sigma(res)
            if s > 0:
                keep = np.abs(res) <= 2.5 * s
                if keep.sum() >= 8:
                    p = np.polyfit(x[ok][keep], img[r, ok][keep], 1)
            slopes[r], offs[r] = p
        else:
            slopes[r], offs[r] = 0.0, np.median(img[r, ok])
    offs = _fill_nan(offs)
    slopes = _fill_nan(slopes)
    return offs[:, None] + slopes[:, None] * x[None, :]


def background_mask(mask, grow=3):
    """Pixels used for estimating the background: everything except the (grown) objects."""
    mask = np.asarray(mask, dtype=bool)
    if grow > 0 and mask.any():
        mask = ndi.binary_dilation(mask, iterations=int(grow))
    bg = ~mask
    return bg if bg.mean() >= 0.1 else np.ones_like(bg)


def masked_flatten(frame, mask, plane_order=1, row_method="Median", grow=3, passes=2):
    """Plane + row alignment estimated outside the mask, then background zero-averaged."""
    work = np.nan_to_num(np.asarray(frame, dtype=np.float64))
    bg = background_mask(mask, grow)
    for _ in range(max(1, passes)):
        work = work - polynomial_background(work, bg, plane_order)
        if row_method != "None":
            work = work - row_model(work, bg, row_method)
    work = work - np.median(work[bg])
    return work.astype(np.float32)


def masked_fft_clean(frame, mask, grow=3, k=6.0, dc_radius=3):
    """Suppress isolated Fourier peaks (scan-line / periodic noise) without touching the low frequencies.

    Peaks are spectrum bins that stand out from the local median of the log-spectrum; their magnitude is
    reduced to that local level and the phase is kept. Objects are replaced by the background median only
    for estimating the spectrum; the correction is applied to the real frame.
    """
    frame = np.nan_to_num(np.asarray(frame, dtype=np.float64))
    bg = background_mask(mask, grow)
    fill = frame.copy()
    fill[~bg] = np.median(frame[bg])
    window = np.outer(np.hanning(frame.shape[0]), np.hanning(frame.shape[1]))
    mean = fill.mean()

    def spectrum(a):
        return np.fft.fftshift(np.fft.fft2(a))

    S = spectrum((fill - mean) * window)
    logp = np.log1p(np.abs(S))
    resid = logp - ndi.median_filter(logp, size=9, mode="nearest")
    s = _mad_sigma(resid) or 1.0
    H, W = frame.shape
    yy, xx = np.mgrid[:H, :W]
    far = np.hypot(yy - H // 2, xx - W // 2) > dc_radius
    peaks = (resid > k * s) & far
    if not peaks.any():
        return frame.astype(np.float32)

    # Attenuation ratio from the windowed spectrum (dimensionless), applied to the real frame's spectrum
    F = spectrum(frame - frame.mean())
    local = np.expm1(ndi.median_filter(logp, size=9, mode="nearest"))
    scale = np.ones(S.shape)
    scale[peaks] = np.minimum(1.0, local[peaks] / np.maximum(np.abs(S)[peaks], 1e-12))
    cleaned = np.real(np.fft.ifft2(np.fft.ifftshift(F * scale))) + frame.mean()
    return cleaned.astype(np.float32)
