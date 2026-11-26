import numpy as np
from PySide6.QtGui import QImage
from PySide6.QtCore import QSize
from PySide6.QtWidgets import QLabel, QSizePolicy


class WrappedLabel(QLabel):
    """Word-wrapped label that does not force its parent wider."""

    def __init__(self, text=""):
        super().__init__()
        self.setWordWrap(True)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.setText(text)

    def setText(self, text):
        for ch in ("\\", "/", "_", "-", "."):
            text = text.replace(ch, ch + "\u200b")
        super().setText(text)

    def minimumSizeHint(self):
        return QSize(0, super().minimumSizeHint().height())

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


def extend_meta_with_stack_info(meta, stack, drift=None, ecc_transforms=None):
    """
    Añade metadatos derivados para trazabilidad completa del análisis.
    No altera los metadatos físicos (nm/pixel, frame_rate, etc.).

    Cambios importantes:
    - Calcula padding relativo respecto a los tamaños originales guardados en meta (x_pixels_original/y_pixels_original)
      y no reescribe esos valores si ya están presentes, evitando la acumulación de padding cuando se llama repetidamente.
    - No muta el `meta` pasado; devuelve un dict extendido.
    """
    if meta is None:
        meta = {}

    extended = dict(meta)

    # Tamaño original (si existe en meta, usar x_pixels_original / y_pixels_original si ya se creó)
    x_orig = meta.get("x_pixels_original", meta.get("x_pixels", None))
    y_orig = meta.get("y_pixels_original", meta.get("y_pixels", None))

    # Tamaño actual del stack
    n_frames = len(stack)
    # soportar stacks que puedan contener canales
    first = np.asarray(stack[0])
    if first.ndim == 3:
        y_curr, x_curr = first.shape[:2]
    else:
        y_curr, x_curr = first.shape

    # Padding aplicado — calcular respecto al original almacenado, no respecto al meta actual
    pad_x = None
    pad_y = None
    if x_orig is not None:
        pad_x = int(max(0, x_curr - x_orig))
    if y_orig is not None:
        pad_y = int(max(0, y_curr - y_orig))

    # Duración total del vídeo
    frame_rate = meta.get("frame_rate", None)
    total_time_s = n_frames / frame_rate if frame_rate else None

    # Sólo establecer x_pixels_original/y_pixels_original si no existían antes — así evitamos sobrescribir
    if "x_pixels_original" not in extended and "x_pixels" in meta:
        extended["x_pixels_original"] = meta.get("x_pixels")
    if "y_pixels_original" not in extended and "y_pixels" in meta:
        extended["y_pixels_original"] = meta.get("y_pixels")

    extended.update({
        "x_pixels_current": x_curr,
        "y_pixels_current": y_curr,
        "padding_x_px": pad_x,
        "padding_y_px": pad_y,
        "n_frames": n_frames,
        "total_time_s": total_time_s,
    })

    # Drift acumulado (si se pasa) — mantener formato compatible
    if drift is not None:
        drift = np.asarray(drift)
        if drift.ndim == 2 and drift.shape[1] >= 2:
            extended["drift_dx_px"] = drift[:, 1].tolist()
            extended["drift_dy_px"] = drift[:, 0].tolist()

    # ECC transforms (si se pasan)
    if ecc_transforms is not None:
        extended["ecc_transforms"] = [m.tolist() for m in ecc_transforms]

    return extended
