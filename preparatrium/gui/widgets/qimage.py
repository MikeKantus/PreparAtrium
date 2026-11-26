"""Conversion of numpy frames to QImage for display.

Moved unchanged from preparatrium.core.ui_utils during the reorganization.
"""
import numpy as np
from PySide6.QtGui import QImage


def frame_to_qimage_safe(frame, percentile_clip=(0.5, 99.5)):
    """
    Convierte cualquier frame (float32/int/uint8) a QImage grayscale seguro.
    - Normaliza float/int a uint8 usando percentiles para evitar outliers.
    - Asegura contiguidad y usa arr.strides[0] como bytes_per_line.
    - Devuelve una copia de QImage para evitar dependencias de memoria.
    """
    if frame is None:
        return QImage()

    arr = np.asarray(frame)

    if arr.ndim != 2:
        raise ValueError("frame must be 2D grayscale")

    # Reemplazar NaN por mínimo
    if np.isnan(arr).any():
        arr = arr.copy()
        arr[np.isnan(arr)] = np.nanmin(arr)

    # Si no es uint8, normalizar con percentiles y convertir
    if arr.dtype != np.uint8:
        a = arr.astype(np.float32)
        lo, hi = percentile_clip
        lo_v = np.percentile(a, lo)
        hi_v = np.percentile(a, hi)
        if hi_v <= lo_v:
            lo_v = np.nanmin(a)
            hi_v = np.nanmax(a)
            if hi_v <= lo_v:
                hi_v = lo_v + 1.0
        a = np.clip(a, lo_v, hi_v)
        a = ((a - lo_v) / (hi_v - lo_v) * 255.0).astype(np.uint8)
        arr = a

    # Asegurar contiguidad
    if not arr.flags['C_CONTIGUOUS']:
        arr = np.ascontiguousarray(arr)

    h, w = arr.shape
    bytes_per_line = arr.strides[0]

    qimg = QImage(arr.data, w, h, bytes_per_line, QImage.Format_Grayscale8)
    return qimg.copy()


def numpy_to_qimage(frame):
    if frame is None:
        return QImage()
    arr = np.asarray(frame)
    if arr.ndim != 2:
        raise ValueError("Frame must be 2D")
    if arr.dtype != np.uint8:
        f = arr.astype(np.float32)
        f = f - np.nanmin(f)
        rng = np.nanmax(f)
        if rng == 0:
            rng = 1.0
        f = (f / rng * 255.0).astype(np.uint8)
        arr = f
    h, w = arr.shape
    bytes_per_line = w
    return QImage(arr.data, w, h, bytes_per_line, QImage.Format_Grayscale8)


# Drift panel version (was gui/drift_panel.py numpy_to_qimage): strides-aware, returns a copy
def numpy_to_qimage_copy(frame):
    """
    Safely convert a 2D NumPy array (grayscale) to QImage.
    Use arr.strides[0] as bytes_per_line, ensure contiguity, and return a copy.
    """
    import numpy as np
    from PySide6.QtGui import QImage

    arr = np.asarray(frame)
    if arr.ndim != 2:
        raise ValueError("numpy_to_qimage: frame must be 2D grayscale")

    # Normalize unless the array is already uint8.
    if arr.dtype != np.uint8:
        a = arr.astype(np.float32)
        a = a - np.nanmin(a)
        rng = np.nanmax(a)
        if rng == 0 or np.isnan(rng):
            rng = 1.0
        arr = (a / rng * 255.0).astype(np.uint8)

    if not arr.flags['C_CONTIGUOUS']:
        arr = np.ascontiguousarray(arr)

    h, w = arr.shape
    bytes_per_line = arr.strides[0]
    qimg = QImage(arr.data, w, h, bytes_per_line, QImage.Format_Grayscale8)
    return qimg.copy()
