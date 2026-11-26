"""Object extraction, linking into tracks, optical-flow tracers and common drift.

Moved unchanged from preparatrium.core.msd_tools during the reorganization.
"""
import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from skimage.measure import label, perimeter as sk_perimeter, regionprops
from skimage.morphology import disk


BIG = 1e6


def make_track(frames, pos, **extra):
    """Standard track record; unspecified per-frame fields are NaN."""
    frames = np.asarray(frames, dtype=int)
    pos = np.asarray(pos, dtype=float)
    n = len(frames)
    nan = np.full(n, np.nan)
    ipos = np.asarray(extra.get("ipos", pos), dtype=float).copy()
    fields = {k: np.asarray(extra.get(k, nan), dtype=float) for k in ("area", "perim", "iarea", "iperim")}
    return {"frames": frames, "pos": pos, "ipos": ipos, **fields}


# ------------------------------------------------------------
#                      Object tracking
# ------------------------------------------------------------
def extract_objects(mask, min_area=20, infl_radius=5):
    """Connected objects of a mask with centroid, perimeter and influence-area statistics.

    The influence area is the object dilated by infl_radius pixels.
    """
    lab = label(mask)
    H, W = lab.shape
    R = int(infl_radius)
    objs = []
    for r in regionprops(lab):
        if r.area < min_area:
            continue
        minr, minc, maxr, maxc = r.bbox
        y0, x0 = max(minr - R, 0), max(minc - R, 0)
        y1, x1 = min(maxr + R, H), min(maxc + R, W)
        crop = lab[y0:y1, x0:x1] == r.label
        infl = ndi.binary_dilation(crop, disk(R)) if R > 0 else crop
        iy, ix = ndi.center_of_mass(infl)
        objs.append({
            "pos": np.array(r.centroid), "area": float(r.area), "perim": float(r.perimeter),
            "ipos": np.array([iy + y0, ix + x0]), "iarea": float(infl.sum()),
            "iperim": float(sk_perimeter(infl)),
            "idx": np.ravel_multi_index(tuple(r.coords.T), lab.shape),
        })
    return objs


def link_objects(dets, max_disp, max_gap):
    """Link per-frame objects into tracks, bridging up to max_gap missing frames.

    The search radius grows as sqrt(gap) (diffusive scaling); overlap with the last mask
    halves the cost so touching continuations are preferred. Returns a list of track records.
    """
    raw = []  # each: {"frames": [...], "dets": [...]}
    active = []
    for f, objs in enumerate(dets):
        active = [i for i in active if f - raw[i]["frames"][-1] <= max_gap + 1]
        used = set()
        if objs and active:
            cost = np.full((len(active), len(objs)), BIG)
            for a, i in enumerate(active):
                last = raw[i]["dets"][-1]
                gap = f - raw[i]["frames"][-1]
                gate = max_disp * np.sqrt(gap)
                for b, o in enumerate(objs):
                    d = float(np.hypot(*(o["pos"] - last["pos"])))
                    if d > gate:
                        continue
                    c = d / gate
                    if gap == 1 and np.intersect1d(last["idx"], o["idx"], assume_unique=True).size:
                        c *= 0.5
                    cost[a, b] = c
            for a, b in zip(*linear_sum_assignment(cost)):
                if cost[a, b] < BIG:
                    raw[active[a]]["frames"].append(f)
                    raw[active[a]]["dets"].append(objs[b])
                    used.add(b)
        for b, o in enumerate(objs):
            if b not in used:
                raw.append({"frames": [f], "dets": [o]})
                active.append(len(raw) - 1)
    tracks = []
    for t in raw:
        d = t["dets"]
        tracks.append(make_track(
            t["frames"], np.array([o["pos"] for o in d]), ipos=np.array([o["ipos"] for o in d]),
            area=[o["area"] for o in d], perim=[o["perim"] for o in d],
            iarea=[o["iarea"] for o in d], iperim=[o["iperim"] for o in d]))
    return tracks


def join_tracks(a, b):
    """Merge two tracks that do not share frames; returns None if they overlap in time."""
    if set(a["frames"]) & set(b["frames"]):
        return None
    frames = np.concatenate([a["frames"], b["frames"]])
    order = np.argsort(frames)
    return make_track(frames[order], np.concatenate([a["pos"], b["pos"]])[order],
                      **{k: np.concatenate([a[k], b[k]])[order]
                         for k in ("ipos", "area", "perim", "iarea", "iperim")})


# ------------------------------------------------------------
#                      Flow tracers
# ------------------------------------------------------------
def flow_tracers(frames_u8, masks, spacing=8, reseed_every=10, progress=None):
    """Advect virtual particles seeded inside the masks through consecutive optical-flow fields.

    A particle ends when it leaves the frame or the mask of the next frame. Seeding is repeated
    every reseed_every frames (0 = first frame only) to keep statistics when objects disappear.
    """
    n, H, W = frames_u8.shape
    flows = []
    for f in range(n - 1):
        flows.append(cv2.calcOpticalFlowFarneback(
            np.ascontiguousarray(frames_u8[f]), np.ascontiguousarray(frames_u8[f + 1]), None,
            pyr_scale=0.5, levels=3, winsize=21, iterations=5, poly_n=7, poly_sigma=1.5, flags=0))
        if progress:
            progress(f)
    step = reseed_every if reseed_every > 0 else n
    ys, xs = np.mgrid[spacing // 2:H:spacing, spacing // 2:W:spacing]
    tracers = []
    for f0 in range(0, n - 1, step):
        sel = masks[f0][ys, xs]
        P = np.stack([ys[sel], xs[sel]], axis=1).astype(np.float32)
        K = len(P)
        if K == 0:
            continue
        alive = np.ones(K, bool)
        length = np.ones(K, int)
        hist = [P.copy()]
        for f in range(f0, n - 1):
            dy = ndi.map_coordinates(flows[f][..., 1], [P[:, 0], P[:, 1]], order=1, mode="nearest")
            dx = ndi.map_coordinates(flows[f][..., 0], [P[:, 0], P[:, 1]], order=1, mode="nearest")
            Pn = P + np.stack([dy, dx], axis=1)
            yi, xi = np.rint(Pn[:, 0]).astype(int), np.rint(Pn[:, 1]).astype(int)
            inside = (yi >= 0) & (yi < H) & (xi >= 0) & (xi < W)
            ok = np.zeros(K, bool)
            ok[inside] = masks[f + 1][yi[inside], xi[inside]]
            alive &= ok
            P = np.where(alive[:, None], Pn, P)
            length += alive
            hist.append(P.copy())
            if not alive.any():
                break
        path = np.stack(hist)
        for k in range(K):
            if length[k] >= 3:
                tracers.append(make_track(np.arange(f0, f0 + length[k]), path[:length[k], k]))
    return tracers


# ------------------------------------------------------------
#                           MSD
# ------------------------------------------------------------
def common_drift(tracks, n_frames, key="pos", min_objects=3):
    """Cumulative median frame-to-frame displacement shared by all tracks (px)."""
    steps = [[] for _ in range(n_frames)]
    for t in tracks:
        fr, p = t["frames"], t[key]
        for k in range(1, len(fr)):
            if fr[k] == fr[k - 1] + 1:
                steps[fr[k]].append(p[k] - p[k - 1])
    drift = np.zeros((n_frames, 2))
    for f in range(1, n_frames):
        drift[f] = drift[f - 1] + (np.median(steps[f], axis=0) if len(steps[f]) >= min_objects else 0)
    return drift
