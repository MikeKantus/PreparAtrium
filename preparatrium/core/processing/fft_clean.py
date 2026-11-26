"""FFT artifact removal fitted on the background (outside an object mask).

Moved unchanged from preparatrium.core.masked_flatten during the reorganization.
"""
import numpy as np
from scipy import ndimage as ndi
from preparatrium.core.processing.advanced_flatten import _mad_sigma, background_mask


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
