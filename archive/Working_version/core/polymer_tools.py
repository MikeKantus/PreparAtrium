"""Polymer detection and profile measurement (ported from Size-o-Matic, napari-free).

All coordinates are (y, x) in pixels. Lengths/widths are converted to nm by the callers.
"""
import networkx as nx
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from skimage.draw import line as skline
from skimage.measure import label, regionprops
from skimage.morphology import binary_closing, disk, skeletonize


def draw_centerline_mask(shape, centerline, width=2):
    mask = np.zeros(shape, dtype=bool)
    H, W = shape
    pts = np.asarray(centerline)
    for k in range(len(pts) - 1):
        rr, cc = skline(int(round(pts[k][0])), int(round(pts[k][1])),
                        int(round(pts[k + 1][0])), int(round(pts[k + 1][1])))
        for w in range(-width, width + 1):
            mask[np.clip(rr + w, 0, H - 1), np.clip(cc + w, 0, W - 1)] = True
    return mask


def cut_mask_along_centerline(mask, centerline, width=1):
    """Remove the pixels under a centerline from the mask."""
    out = mask.copy()
    out[draw_centerline_mask(mask.shape, centerline, width=width)] = False
    return out


def join_mask_endpoints(mask, c1, c2):
    """Bridge the closest pair of endpoints of two centerlines on the mask."""
    ends1 = [tuple(c1[0]), tuple(c1[-1])]
    ends2 = [tuple(c2[0]), tuple(c2[-1])]
    p, q = min(((p, q) for p in ends1 for q in ends2),
               key=lambda pq: (pq[0][0] - pq[1][0]) ** 2 + (pq[0][1] - pq[1][1]) ** 2)
    H, W = mask.shape
    rr, cc = skline(int(round(p[0])), int(round(p[1])), int(round(q[0])), int(round(q[1])))
    out = mask.copy()
    out[np.clip(rr, 0, H - 1), np.clip(cc, 0, W - 1)] = True
    return binary_closing(out, disk(2))


def polyline_length(centerline, px_x=1.0, px_y=1.0):
    pts = np.asarray(centerline, dtype=float)
    if len(pts) < 2:
        return 0.0
    d = np.diff(pts, axis=0)
    return float(np.sum(np.hypot(d[:, 0] * px_y, d[:, 1] * px_x)))


def detect_polymers_from_skeleton(mask, min_length_px=50, min_width_px=2, max_paths=10):
    """Longest skeleton path per component, repeated so touching polymers split.

    Returns list of dicts: label, mask, centerline, length (px), mean_width (px).
    """
    results = []
    labels = label(mask)
    dist_full = distance_transform_edt(mask)
    for p in regionprops(labels):
        mask_i = labels == p.label
        remaining = skeletonize(mask_i).astype(bool)
        for _ in range(max_paths):
            if not np.any(remaining):
                break
            ys, xs = np.nonzero(remaining)
            coords = set(zip(ys.tolist(), xs.tolist()))
            G = nx.Graph()
            for y, x in coords:
                G.add_node((y, x))
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if (dy or dx) and (y + dy, x + dx) in coords:
                            G.add_edge((y, x), (y + dy, x + dx))
            start = next(iter(G.nodes))
            l1 = nx.single_source_shortest_path_length(G, start)
            far = max(l1, key=l1.get)
            l2 = nx.single_source_shortest_path_length(G, far)
            far2 = max(l2, key=l2.get)
            try:
                path = nx.shortest_path(G, source=far, target=far2)
            except Exception:
                path = list(G.nodes)

            centerline = np.array(path, dtype=float)
            ci = np.clip(np.round(centerline).astype(int), 0, np.array(mask.shape) - 1)
            mean_width = 2.0 * float(np.mean(dist_full[ci[:, 0], ci[:, 1]]))

            for node in path:
                remaining[node[0], node[1]] = False
            if len(path) < int(min_length_px) or mean_width < min_width_px:
                if len(path) <= 1:
                    break
                continue

            results.append({
                "label": int(p.label),
                "mask": draw_centerline_mask(mask.shape, centerline, width=2),
                "centerline": centerline,
                "length": polyline_length(centerline),
                "mean_width": mean_width,
            })
    return results


def sample_along(image, centerline, order=1):
    pts = np.asarray(centerline, dtype=float)
    return map_coordinates(np.asarray(image, dtype=float), [pts[:, 0], pts[:, 1]],
                           order=order, mode="nearest")


def measure_diameter(image, centerline, max_width=40, n_samples=200):
    """Half-maximum width (px) of the perpendicular profile at every centerline point."""
    pts = np.asarray(centerline, dtype=float)
    N = len(pts)
    diam = np.full(N, np.nan)
    if N < 2:
        return diam
    tang = np.gradient(pts, axis=0)
    s = np.linspace(-max_width / 2.0, max_width / 2.0, n_samples)
    for i in range(N):
        ty, tx = tang[i]
        norm = np.hypot(ty, tx)
        if norm == 0:
            continue
        py, px = -tx / norm, ty / norm
        prof = map_coordinates(image, [pts[i, 0] + py * s, pts[i, 1] + px * s],
                               order=1, mode="nearest")
        vmin, vmax = prof.min(), prof.max()
        if vmax <= vmin:
            continue
        idx = np.where(prof >= vmin + 0.5 * (vmax - vmin))[0]
        if idx.size:
            diam[i] = abs(s[idx[-1]] - s[idx[0]])
    return diam


def cross_section(image, p0, p1, n_samples=None):
    """Height profile along the segment p0->p1 ((y,x) points).

    Returns (distance_px, values, fwhm_px, peak_to_base).
    """
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    length = float(np.hypot(*(p1 - p0)))
    n = n_samples or max(2, int(np.ceil(length)) + 1)
    t = np.linspace(0.0, 1.0, n)
    pts = p0[None, :] + t[:, None] * (p1 - p0)[None, :]
    vals = sample_along(image, pts)
    dist = t * length
    base, peak = float(vals.min()), float(vals.max())
    fwhm = np.nan
    if peak > base:
        idx = np.where(vals >= base + 0.5 * (peak - base))[0]
        fwhm = float(dist[idx[-1]] - dist[idx[0]])
    return dist, vals, fwhm, peak - base

def persistence_length(centerline_px, px_x, px_y):
    """Compute persistence length from a centerline in pixel coordinates."""
    pts = np.asarray(centerline_px, float)
    diffs = np.diff(pts, axis=0)

    # Tangent angles
    angles = np.arctan2(diffs[:, 0] * px_y, diffs[:, 1] * px_x)

    # Correlation distances (in nm or px depending on px_x/px_y)
    step_nm = np.hypot(diffs[:, 0] * px_y, diffs[:, 1] * px_x)
    s_values = np.cumsum(step_nm)
    max_s = len(angles) // 2

    if max_s < 5:
        return np.nan  # Not enough points

    C = []
    s = []
    for k in range(1, max_s):
        corr = np.cos(angles[:-k] - angles[k:])
        C.append(np.mean(corr))
        s.append(np.mean(s_values[k:] - s_values[:-k]))

    C = np.asarray(C)
    s = np.asarray(s)

    def exp_decay(x, Lp):
        return np.exp(-x / Lp)

    try:
        popt, _ = curve_fit(exp_decay, s, C, p0=[50])
        return float(popt[0])
    except Exception:
        return np.nan