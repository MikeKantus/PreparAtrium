"""Display mapping of a kymograph: brightness / contrast within the Z range.

Moved from gui/kymo_controller.py (KymoController.apply_brightness_contrast) during the reorganization (code unchanged).
"""
import numpy as np


def brightness_contrast(img, brightness, contrast, z_max):
    if img is None:
        return None

    img = img.astype(float)
    if img is None or img.size == 0:
        return img
    mn = img.min()
    mx = img.max()
    if mx <= mn:
        return img

    img_n = (img - mn) / (mx - mn)
    img_z = img_n * z_max

    midpoint = z_max / 2
    out = (img_z - midpoint) * contrast + midpoint + brightness
    out = np.clip(out, 0, z_max)

    return out / z_max
