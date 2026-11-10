"""Per-frame segmentation for MoviTrack (thresholding methods, flattening, cleanup)."""
import numpy as np
from scipy import ndimage as ndi
from skimage import filters, morphology, segmentation
from skimage.feature import peak_local_max

METHODS = ["Otsu", "Li", "Triangle", "Yen", "Isodata", "Mean + k*std", "Local (adaptive)", "Manual"]
BACKGROUNDS = ["None", "Row median", "Plane", "Gaussian"]

DEFAULT_PARAMS = dict(
    background="None", bg_sigma=30.0, sigma=1.0, dark=False, method="Otsu",
    offset=0.0, k=1.0, manual=50.0, block=51, hyst=0.0,
    open=0, close=2, fill=0, min_area=20,
    brightness=0.0, contrast=1.0, upper=100.0,
)


def flatten(img, mode, sigma=30.0):
    """Remove the background so a single threshold works across the frame."""
    img = np.asarray(img, dtype=np.float32)
    if mode == "Row median":
        return img - np.median(img, axis=1, keepdims=True)
    if mode == "Plane":
        H, W = img.shape
        yy, xx = np.mgrid[:H, :W]
        A = np.c_[xx.ravel(), yy.ravel(), np.ones(H * W)]
        coef = np.linalg.lstsq(A[::7], img.ravel()[::7], rcond=None)[0]
        return img - (A @ coef).reshape(H, W).astype(np.float32)
    if mode == "Gaussian":
        return img - ndi.gaussian_filter(img, sigma)
    return img


def _global_threshold(work, method, p, lo, rng):
    try:
        if method == "Otsu":
            return float(filters.threshold_otsu(work))
        if method == "Li":
            return float(filters.threshold_li(work))
        if method == "Triangle":
            return float(filters.threshold_triangle(work))
        if method == "Yen":
            return float(filters.threshold_yen(work))
        if method == "Isodata":
            return float(filters.threshold_isodata(work))
        if method == "Mean + k*std":
            return float(work.mean() + p["k"] * work.std())
        if method == "Manual":
            return float(lo + p["manual"] / 100.0 * rng)
    except Exception:
        pass
    return float(work.mean())


def apply_brightness_contrast(img, brightness, contrast, lo, hi):
    """Linear gain around the mid-range plus an offset (% of range), clipped to [lo, hi]."""
    mid, rng = 0.5 * (lo + hi), hi - lo
    return np.clip((img - mid) * contrast + mid + brightness / 100.0 * rng, lo, hi)


def _remove_small(func, mask, size):
    """Remove regions smaller than size px; skimage >= 0.26 renamed the argument to max_size."""
    try:
        return func(mask, max_size=size - 1)
    except TypeError:
        return func(mask, size)


def segment_frame(img, p):
    """Return (bool mask, info) where info has the processed image and the thresholds used."""
    work = flatten(img, p["background"], p["bg_sigma"])
    if p["sigma"] > 0:
        work = ndi.gaussian_filter(work, p["sigma"])
    if p["dark"]:
        work = -work
    lo, hi = float(work.min()), float(work.max())
    rng = (hi - lo) or 1.0
    if p.get("brightness", 0.0) or p.get("contrast", 1.0) != 1.0:
        work = apply_brightness_contrast(work, p.get("brightness", 0.0), p.get("contrast", 1.0), lo, hi)
    ref = p.get("adapt_ref")
    std = float(work.std()) or 1.0
    if ref:
        # Same position relative to this frame's own distribution as in the reference frame.
        offset = ref["offset_sd"] * std
    else:
        offset = p["offset"] / 100.0 * rng
    offset_sd = offset / std

    low = None
    if p["method"] == "Local (adaptive)":
        th_map = filters.threshold_local(work, int(p["block"]) | 1, method="gaussian") + offset
        mask = work > th_map
        high = float(np.mean(th_map))
    else:
        high = _global_threshold(work, p["method"], p, lo, rng) + offset
        if p["hyst"] > 0:
            low = high - p["hyst"] / 100.0 * rng
            mask = filters.apply_hysteresis_threshold(work, low, high)
        else:
            mask = work > high

    # Upper threshold drops objects brighter than the polymers of interest (debris, aggregates).
    upper = None
    upper_q = None
    if ref:
        if ref.get("upper_q") is not None:
            upper = float(np.quantile(work, ref["upper_q"]))
            upper_q = ref["upper_q"]
            mask = mask & (work <= upper)
    elif p.get("upper", 100.0) < 100.0:
        upper = lo + p["upper"] / 100.0 * rng
        upper_q = float((work <= upper).mean())
        mask = mask & (work <= upper)

    if p["open"] > 0:
        mask = ndi.binary_opening(mask, morphology.disk(int(p["open"])))
    if p["close"] > 0:
        mask = ndi.binary_closing(mask, morphology.disk(int(p["close"])))
    if p["fill"] > 0:
        mask = _remove_small(morphology.remove_small_holes, mask, int(p["fill"]))
    if p["min_area"] > 0:
        mask = _remove_small(morphology.remove_small_objects, mask, int(p["min_area"]))
    return mask.astype(bool), {"image": work, "high": high, "low": low, "upper": upper,
                               "offset_sd": offset_sd, "upper_q": upper_q}


def temporal_majority(masks, window):
    """Majority vote over a sliding window of frames to suppress flicker."""
    if window <= 1:
        return masks
    return ndi.uniform_filter1d(masks.astype(np.float32), size=int(window), axis=0, mode="nearest") > 0.5


def temporal_watershed(mask, previous_mask=None, *, motion_radius=5, peak_distance=8):
    """Split touching components using the previous frame, or distance peaks without history.

    The returned boolean mask contains watershed lines, so its regions remain separate
    for consumers that use connected components rather than integer labels.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("mask must be two-dimensional")
    if motion_radius < 0 or peak_distance < 1:
        raise ValueError("motion radius must be non-negative and peak distance positive")
    if previous_mask is not None:
        previous_mask = np.asarray(previous_mask, dtype=bool)
        if previous_mask.shape != mask.shape:
            raise ValueError("previous mask must have the same shape")

    connectivity = np.ones((3, 3), dtype=bool)
    components, count = ndi.label(mask, structure=connectivity)
    if previous_mask is not None:
        previous, previous_count = ndi.label(previous_mask, structure=connectivity)
    else:
        previous = np.zeros(mask.shape, dtype=np.int32)
        previous_count = 0
    previous_distances = [
        ndi.distance_transform_edt(previous != index)
        for index in range(1, previous_count + 1)
    ]
    result = mask.copy()
    fallback_count = 0
    split_count = 0
    distance = ndi.distance_transform_edt(mask)
    for index in range(1, count + 1):
        component = components == index
        candidates = [d for d in previous_distances if np.any(component & (d <= motion_radius))]
        markers = np.zeros(mask.shape, dtype=np.int32)
        if candidates:
            distances = np.stack(candidates)
            nearest = np.argmin(distances, axis=0)
            for candidate_index in range(len(candidates)):
                seed = component & (nearest == candidate_index) & (distances[candidate_index] <= motion_radius)
                if np.any(seed):
                    scores = np.where(seed, distance, -1)
                    y, x = np.unravel_index(np.argmax(scores), mask.shape)
                    markers[y, x] = candidate_index + 1
        else:
            fallback_count += 1
            coords = peak_local_max(distance, labels=component.astype(np.uint8),
                                    min_distance=peak_distance, exclude_border=False,
                                    threshold_abs=1)
            for marker_index, (y, x) in enumerate(coords, 1):
                markers[y, x] = marker_index
        if np.unique(markers[component][markers[component] > 0]).size < 2:
            continue
        labels = segmentation.watershed(-distance, markers, mask=component,
                                        connectivity=connectivity, watershed_line=True)
        result[component & (labels == 0)] = False
        split_count += 1
    return result, {"split_components": split_count, "fallback_components": fallback_count}
