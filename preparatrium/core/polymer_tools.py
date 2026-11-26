"""Polymer detection and profile measurement (ported from Size-o-Matic, napari-free).

All coordinates are (y, x) in pixels. Lengths/widths are converted to nm by the callers.
"""
import networkx as nx
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates, binary_dilation
from scipy.ndimage import label as ndi_label
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import curve_fit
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


def _skeleton_graph(coords):
    G = nx.Graph()
    for y, x in coords:
        G.add_node((y, x))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if (dy or dx) and (y + dy, x + dx) in coords:
                    G.add_edge((y, x), (y + dy, x + dx))
    return G


def _find_branches(skeleton, main_path, min_length_px):
    """Side branches of a skeleton: pieces left after removing the main path whose
    longest path (from the junction outwards) has at least min_length_px pixels.
    Shorter pieces are treated as spurs and ignored. Returns a list of (N, 2) arrays."""
    taken = np.zeros_like(skeleton, dtype=bool)
    for y, x in main_path:
        taken[y, x] = True
    eight = np.ones((3, 3), dtype=bool)
    branches = []
    stack = [skeleton & ~taken]
    while stack:
        rem = stack.pop()
        lab, n = ndi_label(rem, structure=eight)
        near = binary_dilation(taken, structure=eight)
        for i in range(1, n + 1):
            comp = lab == i
            attach = comp & near
            if not attach.any():
                continue
            coords = set(zip(*[a.tolist() for a in np.nonzero(comp)]))
            G = _skeleton_graph(coords)
            best = None
            for a in zip(*[v.tolist() for v in np.nonzero(attach)]):
                lengths = nx.single_source_shortest_path_length(G, a)
                far = max(lengths, key=lengths.get)
                if best is None or lengths[far] > best[0]:
                    best = (lengths[far], a, far)
            _, a, far = best
            path = nx.shortest_path(G, source=a, target=far)
            if len(path) < int(min_length_px):
                continue
            # Start the branch on the parent skeleton so it visibly connects
            ay, ax = path[0]
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = ay + dy, ax + dx
                    if (dy or dx) and 0 <= yy < taken.shape[0] and 0 <= xx < taken.shape[1] and taken[yy, xx]:
                        path = [(yy, xx)] + path
                        break
                else:
                    continue
                break
            branches.append(np.array(path, dtype=float))
            for y, x in path:
                taken[y, x] = True
            left = comp.copy()
            for y, x in path:
                left[y, x] = False
            stack.append(left)
    return branches


def detect_polymers_from_skeleton(mask, min_length_px=50, min_width_px=2, max_paths=10,
                                  allow_branching=True):
    """Longest skeleton path per connected object, plus its side branches.

    A side branch is kept only if it is at least min_length_px long, so a polymer
    can fork; shorter spurs are ignored.
    Returns list of dicts: label, mask, centerline (main path), branches (list of
    centerlines), n_branches, length (px, main path), mean_width (px).
    """
    results = []
    labels = label(mask)
    dist_full = distance_transform_edt(mask)
    for p in regionprops(labels):
        mask_i = labels == p.label
        skeleton = skeletonize(mask_i).astype(bool)
        if not skeleton.any():
            continue
        coords = set(zip(*[a.tolist() for a in np.nonzero(skeleton)]))
        G = _skeleton_graph(coords)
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
        if len(path) < int(min_length_px) or mean_width < min_width_px:
            continue

        branches = ([clean_centerline(b) for b in _find_branches(skeleton, path, min_length_px)]
                    if allow_branching else [])
        centerline = clean_centerline(centerline)
        poly_mask = draw_centerline_mask(mask.shape, centerline, width=2)
        for b in branches:
            poly_mask |= draw_centerline_mask(mask.shape, b, width=2)
        results.append({
            "label": int(p.label),
            "mask": poly_mask,
            "centerline": centerline,
            "branches": branches,
            "n_branches": len(branches),
            "length": polyline_length(centerline),
            "mean_width": mean_width,
        })
    return results


def sample_along(image, centerline, order=1):
    pts = np.asarray(centerline, dtype=float)
    return map_coordinates(np.asarray(image, dtype=float), [pts[:, 0], pts[:, 1]],
                           order=order, mode="nearest")

def clean_centerline(centerline):
    """Sort centerline points by geodesic order and smooth them."""
    pts = np.asarray(centerline, float)

    # 1. Ordenar por distancia acumulada
    d = np.cumsum(np.r_[0, np.linalg.norm(np.diff(pts, axis=0), axis=1)])
    order = np.argsort(d)
    pts = pts[order]

    # 2. Eliminar puntos duplicados
    _, idx = np.unique(pts, axis=0, return_index=True)
    pts = pts[np.sort(idx)]

    # 3. Suavizado ligero (rolling average)
    if len(pts) > 5:
        pts_smooth = np.copy(pts)
        pts_smooth[1:-1] = (pts[:-2] + pts[1:-1] + pts[2:]) / 3.0
        return pts_smooth

    return pts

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

def _resample_physical(centerline_px, px_x, px_y, n_min=8):
    """Smoothed centerline in physical units resampled at uniform arc spacing.

    Returns (xy (N, 2) in x, y order, ds) or (None, None) if too short.
    """
    pts = np.asarray(centerline_px, float)
    if len(pts) < 3:
        return None, None
    xy = np.column_stack([pts[:, 1] * px_x, pts[:, 0] * px_y])
    seg = np.hypot(*np.diff(xy, axis=0).T)
    s = np.r_[0.0, np.cumsum(seg)]
    total = s[-1]
    if total <= 0:
        return None, None
    ds = min(2.0 * 0.5 * (px_x + px_y), total / n_min)
    n = int(total / ds) + 1
    if n < n_min:
        return None, None
    s_new = np.linspace(0, total, n)
    xy_r = np.column_stack([np.interp(s_new, s, xy[:, 0]), np.interp(s_new, s, xy[:, 1])])
    xy_r = gaussian_filter1d(xy_r, sigma=1.5, axis=0, mode="nearest")
    return xy_r, total / (n - 1)


def _fit_persistence(theta, ds):
    """Fit <cos(theta(s) - theta(s+L))> = exp(-L / Lp) (2D worm-like chain)."""
    n = len(theta)
    max_k = max(3, n // 2)
    ks = np.arange(1, max_k)
    C = np.array([np.mean(np.cos(theta[:-k] - theta[k:])) for k in ks])
    s = ks * ds
    try:
        popt, _ = curve_fit(lambda x, Lp: np.exp(-x / Lp), s, C,
                            p0=[max(s[-1], ds)], bounds=(ds * 1e-2, ds * 1e6))
        return float(popt[0])
    except Exception:
        return np.nan


def persistence_stats(centerline_px, px_x=1.0, px_y=1.0):
    """Shape statistics of one centerline, in the units of px_x / px_y.

    Lp         persistence length from the tangent correlation of the whole chain
    Lp_min/max min and max of the local Lp over sliding windows (1/3 of the chain)
    circularity 4*pi*A / P^2 of the polygon closed by joining start and end (0..1)
    end_to_end, tortuosity (contour length / end-to-end distance)
    """
    nan = float("nan")
    out = dict(Lp=nan, Lp_min=nan, Lp_max=nan, circularity=nan,
               end_to_end=nan, tortuosity=nan)
    xy, ds = _resample_physical(centerline_px, px_x, px_y)
    if xy is None:
        return out
    d = np.gradient(xy, axis=0)
    theta = np.arctan2(d[:, 1], d[:, 0])
    n = len(theta)

    out["Lp"] = _fit_persistence(theta, ds)

    n_w = max(10, n // 3)
    if n >= n_w:
        stride = max(1, n_w // 3)
        local = [_fit_persistence(theta[i:i + n_w], ds)
                 for i in range(0, n - n_w + 1, stride)]
        local = [v for v in local if np.isfinite(v)]
        if local:
            out["Lp_min"], out["Lp_max"] = float(min(local)), float(max(local))

    contour = ds * (n - 1)
    chord = float(np.hypot(*(xy[-1] - xy[0])))
    x, y = xy[:, 0], xy[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    perim = contour + chord
    out["circularity"] = float(min(1.0, 4.0 * np.pi * area / perim ** 2)) if perim > 0 else nan
    out["end_to_end"] = chord
    out["tortuosity"] = contour / chord if chord > 0 else nan
    return out


def persistence_length(centerline_px, px_x, px_y):
    return persistence_stats(centerline_px, px_x, px_y)["Lp"]
