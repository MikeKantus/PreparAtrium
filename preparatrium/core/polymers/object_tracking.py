"""Selecting and tracking one polymer object through a masked stack.

Moved unchanged from preparatrium.core.polymer_track during the reorganization.
"""
import numpy as np
from skimage.measure import label
from scipy.ndimage import label as nd_label
from preparatrium.core.movitrack.tracking import extract_objects
from preparatrium.core.polymers.skeleton import detect_polymers_from_skeleton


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


# Was gui/polymer_tracker_dialog.py _get_component_by_label
def get_component_by_label(mask, label_value):
    """Extract a single connected component from a boolean mask by its label."""
    if not mask.any():
        return None
    labeled, num_features = nd_label(mask)
    if label_value < 1 or label_value > num_features:
        return None
    return labeled == label_value
