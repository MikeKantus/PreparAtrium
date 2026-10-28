"""Object tracking, flow tracers and mean squared displacement (MSD) analysis for MoviTrack.

Positions are (y, x) in pixels; conversion to nm happens in analyze().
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


def track_msd(frames, pos, max_lag):
    """Time-averaged squared displacement per lag (frames); gaps are skipped, not interpolated."""
    f0 = frames[0]
    span = frames[-1] - f0 + 1
    arr = np.full((span, 2), np.nan)
    arr[frames - f0] = pos
    msd = np.full(max_lag, np.nan)
    cnt = np.zeros(max_lag)
    for lag in range(1, min(max_lag, span - 1) + 1):
        sq = np.sum((arr[lag:] - arr[:-lag]) ** 2, axis=1)
        ok = np.isfinite(sq)
        if ok.any():
            msd[lag - 1] = sq[ok].mean()
            cnt[lag - 1] = ok.sum()
    return msd, cnt


def fit_msd(tau, msd, n_fit):
    """Fit MSD = 4*D*tau + 4*sigma^2 (2D) and MSD ~ tau^alpha on the first n_fit lags."""
    t, m = tau[:n_fit], msd[:n_fit]
    ok = np.isfinite(m) & (m > 0)
    if ok.sum() < 3:
        return np.nan, np.nan, np.nan
    slope, inter = np.polyfit(t[ok], m[ok], 1)
    alpha = np.polyfit(np.log(t[ok]), np.log(m[ok]), 1)[0]
    return slope / 4.0, alpha, float(np.sqrt(max(inter, 0.0) / 4.0))


def motion_type(alpha):
    if not np.isfinite(alpha):
        return "-"
    return "sub" if alpha < 0.8 else ("super" if alpha > 1.2 else "normal")


def analyze(tracks, key, px_x, px_y, dt, fit_frac, max_lag, drift, n_frames):
    """Per-track and ensemble MSD (nm^2 when px sizes are nm) with D, alpha and sigma fits."""
    lags = np.arange(1, max_lag + 1)
    tau = lags * dt
    scale = np.array([px_y, px_x])
    dr = common_drift(tracks, n_frames, key) if drift else None
    per = []
    sums = np.zeros(max_lag)
    cnt = np.zeros(max_lag)
    for t in tracks:
        pos = t[key] - (dr[t["frames"]] if dr is not None else 0.0)
        msd, c = track_msd(t["frames"], pos * scale, max_lag)
        span = t["frames"][-1] - t["frames"][0]
        nfit = min(max_lag, max(3, int(round(fit_frac * span))))
        D, a, s = fit_msd(tau, msd, nfit)
        per.append({"msd": msd, "cnt": c, "D": D, "alpha": a, "sigma": s, "nfit": nfit})
        ok = c > 0
        sums[ok] += msd[ok] * c[ok]
        cnt += c
    with np.errstate(all="ignore"):
        ens = np.where(cnt > 0, sums / cnt, np.nan)
        if per:
            M = np.array([p["msd"] for p in per])
            n_valid = np.sum(np.isfinite(M), axis=0)
            sem = np.where(n_valid > 1, np.nanstd(M, axis=0) / np.sqrt(n_valid), np.nan)
        else:
            sem = np.full(max_lag, np.nan)
    nfit_e = max(3, int(round(fit_frac * max_lag)))
    D, a, s = fit_msd(tau, ens, nfit_e)
    return {"lags": lags, "tau": tau, "tracks": per, "ens": ens, "sem": sem, "cnt": cnt,
            "D": D, "alpha": a, "sigma": s, "nfit": nfit_e}
