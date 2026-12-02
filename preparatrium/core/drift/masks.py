"""Otsu sample mask and morphological cleaning used by the drift tools.

Moved unchanged from preparatrium.core.drift_tools during the reorganization.
"""
import numpy as np
import cv2


def sample_mask_otsu(frame):
    # Ensure uint8.
    if frame.dtype != np.uint8:
        a = frame.astype(np.float32)
        a = a - np.nanmin(a)
        rng = np.nanmax(a)
        if rng == 0 or np.isnan(rng):
            rng = 1.0
        frame_u8 = (a / rng * 255.0).astype(np.uint8)
    else:
        frame_u8 = frame

    # Blur.
    blur = cv2.GaussianBlur(frame_u8, (5, 5), 0)

    # Otsu threshold.
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return mask // 255


def clean_mask(mask):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask
