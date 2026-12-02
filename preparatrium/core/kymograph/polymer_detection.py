"""Polymer detection in one frame for the kymograph panel (threshold + morphology + skeleton).

Moved from gui/kymo_model.py (module helpers, KymoModel.detect_polymers) during the reorganization (code unchanged).
"""
import numpy as np
from scipy import ndimage

# skimage imports are optional — use them if available for nicer morphology/otsu
try:
    from skimage import filters, morphology, measure
    _HAS_SKIMAGE = True
except Exception:
    _HAS_SKIMAGE = False
    # provide minimal fallbacks
    def _median_threshold(img):
        # fallback: simple percentile
        return np.percentile(img[~np.isnan(img)], 90)

    class morphology:
        @staticmethod
        def remove_small_objects(mask, min_size=10):
            # naive implementation using scipy.ndimage
            lbl, n = ndimage.label(mask)
            sizes = ndimage.sum(mask, lbl, range(1, n+1))
            good = np.zeros(n+1, dtype=bool)
            for i, s in enumerate(sizes, start=1):
                if s >= min_size:
                    good[i] = True
            return good[lbl]

    class measure:
        @staticmethod
        def label(mask):
            lbl, _ = ndimage.label(mask)
            return lbl

        @staticmethod
        def regionprops(lbl):
            # very small fallback: return objects with area and bbox approximations
            props = []
            for val in np.unique(lbl):
                if val == 0:
                    continue
                m = lbl == val
                coords = np.column_stack(np.where(m))
                miny, minx = coords.min(axis=0)
                maxy, maxx = coords.max(axis=0)
                area = coords.shape[0]
                class _Prop:
                    pass
                p = _Prop()
                p.bbox = (miny, minx, maxy, maxx)
                p.area = int(area)
                p.centroid = coords.mean(axis=0)
                p.major_axis_length = None
                p.minor_axis_length = None
                p.label = int(val)
                props.append(p)
            return props

    class filters:
        @staticmethod
        def threshold_otsu(img):
            return _median_threshold(img)


def _order_centerline_points(coords_yx):
    """Sort centerline coordinates (y, x) sequentially along the skeleton curve."""
    if len(coords_yx) == 0:
        return []
    if len(coords_yx) <= 2:
        return [(int(x), int(y)) for y, x in coords_yx]

    pts = np.column_stack((coords_yx[:, 1], coords_yx[:, 0])).astype(float)
    n = len(pts)

    centroid = pts.mean(axis=0)
    dists_from_center = np.linalg.norm(pts - centroid, axis=1)
    start_idx = np.argmax(dists_from_center)

    ordered = [pts[start_idx]]
    mask = np.ones(n, dtype=bool)
    mask[start_idx] = False

    curr_pt = pts[start_idx]
    while np.any(mask):
        rem_indices = np.where(mask)[0]
        rem_pts = pts[rem_indices]
        dists = np.linalg.norm(rem_pts - curr_pt, axis=1)
        nearest_rel = np.argmin(dists)
        nearest_idx = rem_indices[nearest_rel]

        if dists[nearest_rel] > 15.0:
            break

        curr_pt = pts[nearest_idx]
        ordered.append(curr_pt)
        mask[nearest_idx] = False

    return [(int(p[0]), int(p[1])) for p in ordered]


def detect_polymers(raw_img, min_size_px, elongation_thresh, sigma, threshold_method, sensitivity, polymers):
    """Append the detected polymers of `raw_img` to `polymers` (list) and return it."""
    # Normalize
    img = raw_img - np.nanmin(raw_img)
    if np.nanmax(img) > 0:
        img = img / np.nanmax(img)

    # 1. Gaussian filter to smooth noise
    if sigma > 0:
        if _HAS_SKIMAGE:
            filtered_img = filters.gaussian(img, sigma=sigma)
        else:
            filtered_img = ndimage.gaussian_filter(img, sigma=sigma)
    else:
        filtered_img = img

    # 2. Thresholding
    if threshold_method == "Percentil":
        perc = max(10.0, min(99.0, 90.0 / max(0.1, sensitivity)))
        th = np.percentile(filtered_img[~np.isnan(filtered_img)], perc)
    else:  # "Otsu"
        try:
            if _HAS_SKIMAGE:
                base_th = filters.threshold_otsu(filtered_img)
            else:
                base_th = np.percentile(filtered_img[~np.isnan(filtered_img)], 90)
        except Exception:
            base_th = np.percentile(filtered_img[~np.isnan(filtered_img)], 90)
        th = base_th / max(0.1, sensitivity)

    mask = filtered_img >= th

    # 3. Morphological cleaning
    min_obj_size = max(1, int(min_size_px // 4))
    mask = morphology.remove_small_objects(mask, min_size=min_obj_size)
    mask = morphology.binary_closing(mask, morphology.disk(3))
    mask = ndimage.binary_fill_holes(mask)

    labels = measure.label(mask)
    props = measure.regionprops(labels)

    for i, prop in enumerate(props, start=1):
        if prop.area < min_size_px:
            continue
        minor_len = getattr(prop, 'axis_minor_length', getattr(prop, 'minor_axis_length', None))
        major_len = getattr(prop, 'axis_major_length', getattr(prop, 'major_axis_length', None))
        if minor_len is not None and minor_len > 0 and major_len is not None:
            elong = max(major_len / (minor_len + 1e-6), 1.0)
        else:
            elong = 1.0
        if elong < elongation_thresh:
            continue

        p = {
            'label': f'poly_{i}',
            'mask': (labels == prop.label),
            'bbox': prop.bbox,
            'centroid': prop.centroid,
            'area': prop.area,
            'major_axis_length': major_len,
            'minor_axis_length': minor_len,
        }
        # Skeletonize mask and order coordinates
        try:
            if _HAS_SKIMAGE:
                skel = morphology.skeletonize(p['mask'])
            else:
                skel = ndimage.distance_transform_edt(p['mask']) > 0
            coords = np.column_stack(np.where(skel))
            centerline = _order_centerline_points(coords)
        except Exception:
            centerline = []

        p['centerline'] = centerline
        polymers.append(p)

    return polymers
