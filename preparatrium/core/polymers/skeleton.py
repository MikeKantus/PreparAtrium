"""Polymer centerlines from skeletons: masks, cut/join, branches, detection.

Moved unchanged from preparatrium.core.polymer_tools during the reorganization.
"""
import networkx as nx
import numpy as np
from scipy.ndimage import distance_transform_edt, binary_dilation
from scipy.ndimage import label as ndi_label
from skimage.draw import line as skline
from skimage.measure import label, regionprops
from skimage.morphology import binary_closing, disk, skeletonize
from preparatrium.core.polymers.measurements import polyline_length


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
