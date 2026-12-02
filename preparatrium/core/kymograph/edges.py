"""Polymer edge detection in a kymograph (gradient, Z threshold, Otsu per row, segment selection).

Moved from gui/kymo_controller.py (KymoController.detect_polymer_edges, _select_segment_with_templates) during the reorganization (code unchanged).
"""
import numpy as np
from skimage.filters import threshold_otsu


def detect_polymer_edges(kymo_roi, z_threshold, edge_sensitivity, pixel_size, select_segment):
    img = kymo_roi
    if img is None:
        return None, None, None, None

    H, W = img.shape

    # X-gradient to enhance edges
    grad = np.abs(np.gradient(img, axis=1))
    img_use = grad

    ys = []
    xs_left = []
    xs_right = []

    first_valid_y = None

    for y in range(H):
        row = img_use[y, :].copy()

        # 1) Apply Z threshold on the smoothed image
        base_row = kymo_roi[y, :]
        mask_z = base_row >= z_threshold
        row = np.where(mask_z, row, 0.0)

        if np.all(row == 0):
            continue

        # 2) Otsu on thresholded row
        try:
            t = threshold_otsu(row[row > 0])
        except Exception:
            continue

        mask = row > t
        idx = np.where(mask)[0]

        if len(idx) == 0:
            continue

        # 3) Connected segments
        segments = []
        start = idx[0]
        for i in range(1, len(idx)):
            if idx[i] != idx[i - 1] + 1:
                segments.append((start, idx[i - 1]))
                start = idx[i]
        segments.append((start, idx[-1]))

        seg_lengths = [(b - a) for (a, b) in segments]
        max_len = max(seg_lengths)

        # 4) Length filtering (edge_sensitivity)
        threshold_len = (1 - edge_sensitivity) * max_len
        candidates = [seg for seg in segments if (seg[1] - seg[0]) >= threshold_len]

        if not candidates:
            continue

        if first_valid_y is None:
            first_valid_y = y

        # 5) Template matching if available
        best = select_segment(candidates, y)
        if best is None:
            best = candidates[0]

        xs_left.append(best[0])
        xs_right.append(best[1])
        ys.append(y)

    if not ys:
        return None, None, None, None

    ys = np.array(ys)
    xs_left = np.array(xs_left)
    xs_right = np.array(xs_right)

    # 6) Trim to start at first valid row
    if first_valid_y is not None:
        mask_valid = ys >= first_valid_y
        ys = ys[mask_valid]
        xs_left = xs_left[mask_valid]
        xs_right = xs_right[mask_valid]

    if len(ys) == 0:
        return None, None, None, None

    # Use segment center as robust measurement
    values = (xs_left + xs_right) / 2.0 * pixel_size

    return ys, xs_left, xs_right, values


def select_segment_with_templates(segments, y, profiles):
    if not profiles:
        return None

    best_seg = None
    best_dist = 1e9

    for seg in segments:
        a, b = seg
        x_mid = (a + b) / 2.0

        for profile in profiles:
            ys = profile.get("ys", None)
            xs = profile.get("xs", None)
            if ys is None or xs is None or len(ys) == 0:
                continue

            idx = np.argmin(np.abs(ys - y))
            x_template = xs[idx]

            dist = abs(x_mid - x_template)
            if dist < best_dist:
                best_dist = dist
                best_seg = seg

    return best_seg
