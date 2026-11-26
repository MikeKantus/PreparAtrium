"""Tracking of one user-selected polymer and of its longitudinal segments.

Workflow: pick a seed mask on a reference frame -> follow that object through the
per-frame masks (bridging temporary disappearances) -> split its centerline into
segments -> follow each segment with local template matching -> decompose the motion
into translation / rotation / deformation and compute per-segment and whole-polymer MSD.

Coordinates are (y, x) in pixels. Pure numpy/scipy/cv2/skimage: no Qt, so the module
also runs headless and in tests.
"""
import numpy as np
import cv2
from skimage.measure import label

from preparatrium.core.msd_tools import extract_objects, track_msd, fit_msd
from preparatrium.core.polymer_tools import detect_polymers_from_skeleton, draw_centerline_mask


def select_component(mask, seed_mask=None, point=None):
    """Return (component_mask, label_id) of the connected component of `mask` that
    overlaps `seed_mask` the most, or that contains `point` = (y, x)."""
    lab = label(np.asarray(mask, dtype=bool))
    if seed_mask is not None:
        seed = np.asarray(seed_mask, dtype=bool)
        if not seed.any():
            raise ValueError("seed_mask is empty")
        counts = np.bincount(lab[seed].ravel())
        counts[0] = 0
        best = int(np.argmax(counts))
        if counts[best] == 0:
            raise ValueError("seed_mask does not overlap any component")
        return lab == best, best
    if point is not None:
        y, x = int(round(point[0])), int(round(point[1]))
        best = int(lab[min(max(y, 0), lab.shape[0] - 1), min(max(x, 0), lab.shape[1] - 1)])
        if best == 0:
            raise ValueError("point is not on any component")
        return lab == best, best
    raise ValueError("provide seed_mask or point")


def _gap_runs(present):
    runs = []
    miss = np.flatnonzero(~present)
    if len(miss):
        start = prev = miss[0]
        for m in miss[1:]:
            if m != prev + 1:
                runs.append((int(start), int(prev)))
                start = m
            prev = m
        runs.append((int(start), int(prev)))
    return runs


def track_selected_object(masks, seed_mask, seed_frame=0, max_disp=15.0, max_gap=5,
                          min_area=20, infl_radius=5, confirm_fn=None,
                          uncertainty_cost=0.7, ambig_margin=0.15):
    """Follow the object selected by `seed_mask` on `seed_frame` through `masks` (T, H, W).

    The search gate grows as max_disp * sqrt(gap), so a polymer that disappears for a
    few frames (detachment) is re-acquired; a disappearance longer than max_gap ends
    the track in that direction (permanent loss).

    If `confirm_fn` is given, it is called whenever the best candidate is uncertain
    (cost > uncertainty_cost) or ambiguous (a second candidate within ambig_margin):
    confirm_fn(frame=f, kind="object", candidates=[{pos, area, cost}, ...],
    last_pos=...) must return the index of the chosen candidate, or None to treat the
    frame as missing. Returns None if the seed matches nothing, else a dict with
    per-frame arrays (NaN while missing): present (T,), pos (T, 2), area (T,), plus the
    missing-frame gap runs and the selected track's frame list.
    """
    masks = np.asarray(masks, dtype=bool)
    T = len(masks)
    dets = [extract_objects(masks[f], min_area=min_area, infl_radius=infl_radius)
            for f in range(T)]
    seed_idx = np.flatnonzero(np.asarray(seed_mask, dtype=bool))
    seed_objs = [o for o in dets[seed_frame]
                 if np.intersect1d(o["idx"], seed_idx, assume_unique=True).size]
    if not seed_objs:
        return None
    seed_obj = max(seed_objs, key=lambda o: np.intersect1d(o["idx"], seed_idx, assume_unique=True).size)

    pos = np.full((T, 2), np.nan)
    area = np.full(T, np.nan)
    present = np.zeros(T, bool)
    pos[seed_frame] = seed_obj["pos"]
    area[seed_frame] = seed_obj["area"]
    present[seed_frame] = True

    def extend(direction):
        f, last, gap = seed_frame, seed_obj, 0
        while True:
            f += direction
            if f < 0 or f >= T:
                break
            gap += 1
            gate = max_disp * np.sqrt(gap)
            cands = []
            for o in dets[f]:
                d = float(np.hypot(*(o["pos"] - last["pos"])))
                if d > gate:
                    continue
                c = d / gate
                if gap == 1 and np.intersect1d(last["idx"], o["idx"], assume_unique=True).size:
                    c *= 0.5
                cands.append((c, o))
            if not cands:
                if gap > max_gap:
                    break
                continue
            cands.sort(key=lambda t: t[0])
            best_cost, best = cands[0]
            ambiguous = len(cands) > 1 and cands[1][0] <= best_cost + ambig_margin
            if confirm_fn is not None and (best_cost > uncertainty_cost or ambiguous):
                choice = confirm_fn(
                    frame=f, kind="object", last_pos=last["pos"].copy(),
                    candidates=[{"pos": o["pos"].copy(), "area": o["area"], "cost": c}
                                for c, o in cands])
                if choice is None or not (0 <= int(choice) < len(cands)):
                    if gap > max_gap:
                        break
                    continue
                best = cands[int(choice)][1]
            pos[f] = best["pos"]
            area[f] = best["area"]
            present[f] = True
            last, gap = best, 0

    extend(+1)
    extend(-1)
    return {
        "seed_frame": int(seed_frame),
        "frames": np.flatnonzero(present),
        "present": present,
        "pos": pos,
        "area": area,
        "gaps": _gap_runs(present),
    }


def centerline_of(mask, min_length_px=10):
    """Longest skeleton path of a single-component mask as (N, 2) (y, x) float array,
    or None if the mask has no usable polymer."""
    polys = detect_polymers_from_skeleton(
        np.asarray(mask, dtype=bool), min_length_px=min_length_px,
        min_width_px=0, max_paths=1, allow_branching=False)
    if not polys:
        return None
    return polys[0]["centerline"]


def split_centerline(centerline, n_segments=None, segment_length_px=None):
    """Split a centerline into index ranges of nearly equal arc length.

    Returns a list of (i0, i1) tuples (i1 exclusive) that tile the whole centerline.
    """
    pts = np.asarray(centerline, dtype=float)
    n = len(pts)
    if n < 2:
        return [(0, n)]
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.r_[0.0, np.cumsum(seg)]
    total = s[-1]
    if segment_length_px is not None and segment_length_px > 0:
        k = int(np.ceil(total / float(segment_length_px)))
    else:
        k = int(n_segments or 5)
    k = max(1, min(k, n - 1))
    edges = np.linspace(0.0, total, k + 1)
    cuts = np.searchsorted(s, edges[1:-1], side="right")
    bounds = np.r_[0, cuts, n]
    splits = [(int(bounds[i]), int(bounds[i + 1]) + (1 if i < k - 1 else 0))
              for i in range(k)]
    return splits


def segment_masks(shape, centerline, splits, width=2):
    """Boolean (K, H, W) mask per centerline segment."""
    pts = np.asarray(centerline, dtype=float)
    out = np.zeros((len(splits), int(shape[0]), int(shape[1])), dtype=bool)
    for k, (i0, i1) in enumerate(splits):
        sub = pts[i0:i1]
        if len(sub) == 1:
            sub = np.repeat(sub, 2, axis=0)
        if len(sub) >= 2:
            out[k] = draw_centerline_mask(shape, sub, width=width)
    return out


def track_segments(frames, seg_masks_ref, ref_frame=0, obj_track=None, search_radius=30,
                   max_gap=5, min_score=0.4, gap_growth=2.0, confirm_fn=None,
                   uncertain_band=0.15, ambig_margin=0.05):
    """Follow each reference segment mask through `frames` (T, H, W) by local template
    matching (TM_CCOEFF_NORMED) in a window around the predicted position.

    The prediction is the tracked object centroid (`obj_track` from track_selected_object)
    plus the segment offset at ref_frame; the window grows with the number of consecutive
    missing frames. A run of more than max_gap low-score frames stops that segment.

    If `confirm_fn` is given, it is called when the best match score is below min_score
    (but within uncertain_band) or when several peaks are almost equally good: call
    confirm_fn(frame=f, kind="segment", segment=k, candidates=[{pos, score}, ...],
    last_pos=...) and return the chosen index, or None to treat the frame as missing.
    Returns pos (K, T, 2) in (y, x) with NaN while missing, and scores (K, T).
    """
    frames = np.asarray(frames, dtype=np.float32)
    T, H, W = frames.shape
    K = len(seg_masks_ref)
    ref = frames[ref_frame]
    templates = []
    for k in range(K):
        ys, xs = np.nonzero(seg_masks_ref[k])
        if len(ys) == 0:
            templates.append(None)
            continue
        y0, y1 = max(ys.min() - 2, 0), min(ys.max() + 3, H)
        x0, x1 = max(xs.min() - 2, 0), min(xs.max() + 3, W)
        th, tw = y1 - y0, x1 - x0
        templates.append((ref[y0:y1, x0:x1], (y0, x0),
                          np.array([y0 + th / 2.0, x0 + tw / 2.0])))

    union = np.zeros((H, W), dtype=bool)
    for m in seg_masks_ref:
        union |= m
    uy, ux = np.nonzero(union)
    ref_centroid = np.array([uy.mean(), ux.mean()]) if len(uy) else np.array([np.nan, np.nan])
    if obj_track is not None:
        obj_cent = np.where(obj_track["present"][:, None], obj_track["pos"], np.nan)
    else:
        obj_cent = np.tile(ref_centroid, (T, 1))

    pos = np.full((K, T, 2), np.nan)
    scores = np.full((K, T), np.nan)
    for k in range(K):
        if templates[k] is None:
            continue
        tmpl, (ty0, tx0), seg_cent = templates[k]
        th, tw = tmpl.shape
        offset = seg_cent - ref_centroid
        last = seg_cent
        gap = 0
        for f in range(T):
            if f == ref_frame:
                pos[k, f] = seg_cent
                scores[k, f] = 1.0
                last, gap = seg_cent, 0
                continue
            c = obj_cent[f]
            pred = c + offset if np.isfinite(c).all() else last
            half = int(search_radius + gap_growth * np.sqrt(gap))
            cy, cx = int(round(pred[0])), int(round(pred[1]))
            wy0, wy1 = max(cy - half, 0), min(cy + half + 1, H)
            wx0, wx1 = max(cx - half, 0), min(cx + half + 1, W)
            win = frames[f, wy0:wy1, wx0:wx1]
            found = False
            asked = False
            if win.shape[0] >= th and win.shape[1] >= tw:
                res = cv2.matchTemplate(win, tmpl, cv2.TM_CCOEFF_NORMED)
                if np.isfinite(res).any():
                    max_val = float(np.nanmax(res))
                    scores[k, f] = max_val
                    cand = np.argwhere(res >= max(min_score, max_val - ambig_margin))
                    cand_all = np.argwhere(res >= max(min_score - uncertain_band,
                                                      max_val - ambig_margin))
                    if confirm_fn is not None and len(cand_all) and (max_val < min_score or len(cand) > 1):
                        asked = True
                        choice = confirm_fn(
                            frame=f, kind="segment", segment=k, last_pos=last.copy(),
                            candidates=[{"pos": (wy0 + c[0] + th / 2.0, wx0 + c[1] + tw / 2.0),
                                         "score": float(res[tuple(c)])} for c in cand_all])
                        if choice is not None and 0 <= int(choice) < len(cand_all):
                            loc = cand_all[int(choice)]
                            pos[k, f] = (wy0 + loc[0] + th / 2.0, wx0 + loc[1] + tw / 2.0)
                            last, gap = pos[k, f], 0
                            found = True
                    if not found and not asked and len(cand):
                        centers = cand.astype(float) + np.array([th / 2.0, tw / 2.0])
                        pred_local = np.array([pred[0] - wy0, pred[1] - wx0])
                        j = int(np.argmin(np.hypot(*(centers - pred_local).T)))
                        loc = cand[j]
                        pos[k, f] = (wy0 + loc[0] + th / 2.0, wx0 + loc[1] + tw / 2.0)
                        last, gap = pos[k, f], 0
                        found = True
            if not found:
                gap += 1
                if gap > max_gap:
                    break
    return pos, scores


def segment_displacements(pos):
    """Per-segment displacement between consecutive frames: disp (K, T-1, 2), NaN when
    either endpoint is missing."""
    pos = np.asarray(pos, dtype=float)
    d = np.diff(pos, axis=1)
    bad = ~np.isfinite(pos[:, 1:]) | ~np.isfinite(pos[:, :-1])
    return np.where(bad, np.nan, d)


def _fit_similarity(P, Q):
    """Least-squares 2D similarity transform (rotation + uniform scale + translation)
    mapping P (n, 2) onto Q (n, 2). Returns (trans, theta, scale, resid_rms)."""
    cp, cq = P.mean(axis=0), Q.mean(axis=0)
    P0, Q0 = P - cp, Q - cq
    a = float((Q0 * P0).sum())
    b = float((Q0[:, 0] * P0[:, 1] - Q0[:, 1] * P0[:, 0]).sum())
    theta = float(np.arctan2(b, a))
    denom = float((P0 ** 2).sum())
    scale = float(np.hypot(a, b) / denom) if denom > 0 else 1.0
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    trans = cq - scale * (R @ cp)
    resid = Q - (scale * (P @ R.T) + trans)
    return trans, theta, scale, float(np.sqrt((resid ** 2).sum(axis=1).mean()))


def motion_decomposition(pos):
    """Per consecutive frame pair, decompose segment motion into translation, rotation,
    uniform scale and residual deformation. Returns dict of arrays over T-1 steps:
    trans (T-1, 2) in px, rot_deg, scale, resid_rms, n_seg."""
    pos = np.asarray(pos, dtype=float)
    K, T, _ = pos.shape
    out = {"trans": np.full((T - 1, 2), np.nan), "rot_deg": np.full(T - 1, np.nan),
           "scale": np.full(T - 1, np.nan), "resid_rms": np.full(T - 1, np.nan),
           "n_seg": np.zeros(T - 1)}
    for f in range(T - 1):
        P, Q = pos[:, f], pos[:, f + 1]
        ok = np.isfinite(P).all(axis=1) & np.isfinite(Q).all(axis=1)
        if ok.sum() < 2:
            continue
        trans, theta, scale, resid = _fit_similarity(P[ok], Q[ok])
        out["trans"][f] = trans
        out["rot_deg"][f] = np.degrees(theta)
        out["scale"][f] = scale
        out["resid_rms"][f] = resid
        out["n_seg"][f] = int(ok.sum())
    return out


def segment_msd(pos, max_lag, px_x=1.0, px_y=1.0, dt=1.0):
    """Per-segment time-averaged MSD (physical units) plus the ensemble curve and its
    D / alpha / sigma fit. Gaps are skipped, not interpolated."""
    pos = np.asarray(pos, dtype=float)
    K, T, _ = pos.shape
    scale = np.array([px_y, px_x])
    max_lag = int(min(max_lag, T - 1))
    msd = np.full((K, max_lag), np.nan)
    cnt = np.zeros((K, max_lag))
    for k in range(K):
        fr = np.flatnonzero(np.isfinite(pos[k]).all(axis=1))
        if len(fr) < 2:
            continue
        m, c = track_msd(fr, pos[k, fr] * scale, max_lag)
        msd[k], cnt[k] = m, c
    lags = np.arange(1, max_lag + 1)
    tau = lags * dt
    with np.errstate(all="ignore"):
        w = cnt > 0
        num = np.where(w, msd * cnt, 0.0).sum(axis=0)
        den = np.where(w, cnt, 1).sum(axis=0)
        ens = np.where(den > 0, num / np.maximum(den, 1), np.nan)
    D, alpha, sigma = fit_msd(tau, ens, max(3, max_lag // 4))
    return {"lags": lags, "tau": tau, "msd": msd, "cnt": cnt, "ens": ens,
            "D": D, "alpha": alpha, "sigma": sigma}


def quiver_vectors(pos, disp=None):
    """Flatten per-segment displacements into quiver rows (x, y, dx, dy) over consecutive
    frame pairs; rows with missing endpoints are dropped."""
    pos = np.asarray(pos, dtype=float)
    if disp is None:
        disp = segment_displacements(pos)
    rows = []
    K, Tm1, _ = disp.shape
    for k in range(K):
        for f in range(Tm1):
            if np.isfinite(disp[k, f]).all() and np.isfinite(pos[k, f]).all():
                rows.append((pos[k, f, 1], pos[k, f, 0], disp[k, f, 1], disp[k, f, 0]))
    return np.asarray(rows, dtype=float).reshape(-1, 4)


def analyze_selected_polymer(frames, masks, seed_mask, seed_frame=0, n_segments=5,
                             segment_length_px=None, width=2, max_disp=15.0, max_gap=5,
                             min_area=20, search_radius=30, min_score=0.4,
                             max_lag=None, px_x=1.0, px_y=1.0, dt=1.0,
                             confirm_fn=None, uncertainty_cost=0.7, ambig_margin=0.15,
                             uncertain_band=0.15):
    """Full selected-polymer analysis: object track, segment tracks, per-segment vector
    map, motion decomposition and MSD (whole polymer + per segment).

    frames: (T, H, W) height stack; masks: (T, H, W) bool per-frame segmentation;
    seed_mask: bool (H, W) selecting the polymer on seed_frame.
    """
    masks = np.asarray(masks, dtype=bool)
    frames = np.asarray(frames, dtype=np.float32)
    T = len(frames)
    comp, seed_label = select_component(masks[seed_frame], seed_mask=seed_mask)
    obj = track_selected_object(masks, seed_mask, seed_frame=seed_frame, max_disp=max_disp,
                                max_gap=max_gap, min_area=min_area, confirm_fn=confirm_fn,
                                uncertainty_cost=uncertainty_cost, ambig_margin=ambig_margin)
    if obj is None:
        raise ValueError("seed_mask does not match any object on seed_frame")
    centerline = centerline_of(comp)
    if centerline is None or len(centerline) < 4:
        raise ValueError("selected object has no usable centerline")
    splits = split_centerline(centerline, n_segments=n_segments,
                              segment_length_px=segment_length_px)
    seg_m = segment_masks(masks.shape[1:], centerline, splits, width=width)
    seg_pos, seg_scores = track_segments(frames, seg_m, ref_frame=seed_frame, obj_track=obj,
                                         search_radius=search_radius, max_gap=max_gap,
                                         min_score=min_score, confirm_fn=confirm_fn,
                                         uncertain_band=uncertain_band, ambig_margin=ambig_margin)
    disp = segment_displacements(seg_pos)
    decomp = motion_decomposition(seg_pos)
    max_lag = int(max_lag or min(30, T - 1))
    scale = np.array([px_y, px_x])
    fr = obj["frames"]
    msd_whole, cnt_whole = track_msd(fr, obj["pos"][fr] * scale, max_lag)
    D, alpha, sigma = fit_msd(np.arange(1, max_lag + 1) * dt, msd_whole, max(3, max_lag // 4))
    return {
        "seed_frame": int(seed_frame),
        "seed_label": seed_label,
        "object": obj,
        "centerline": centerline,
        "splits": splits,
        "segment_masks": seg_m,
        "seg_pos": seg_pos,
        "seg_scores": seg_scores,
        "seg_disp": disp,
        "decomposition": decomp,
        "quiver": quiver_vectors(seg_pos, disp),
        "msd_whole": {"lags": np.arange(1, max_lag + 1), "msd": msd_whole, "cnt": cnt_whole,
                      "D": D, "alpha": alpha, "sigma": sigma},
        "msd_segments": segment_msd(seg_pos, max_lag, px_x=px_x, px_y=px_y, dt=dt),
    }
