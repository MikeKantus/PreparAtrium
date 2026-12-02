"""MoviTrack file outputs: heatmap and vector CSVs, masked video (.npz + preview AVI), profile and MSD CSVs,
polymer tracking CSVs.

Moved from gui/movitrack_window.py, gui/movitrack_mask_editor.py, gui/movitrack_msd_panel.py, gui/polymer_tracker_dialog.py during the reorganization (code unchanged).
"""
import csv
import json

import cv2
import numpy as np

from preparatrium.core.movitrack.msd import motion_type


def write_heatmap_csv(path, residence):
    np.savetxt(path, residence, delimiter=",", fmt="%.6f")


def write_vector_csv(path, vector_data):
    np.savetxt(
        path, vector_data, delimiter=",", comments="", fmt=["%d"] + ["%.6f"] * 7,
        header="particle_id,x_px,y_px,dx_px,dy_px,magnitude_px,magnitude_nm,angle_deg_clockwise_from_right")


def save_masked_video(path, raw_stack, stack, custom_mask, meta):
    """Masked stack + masks + metadata as .npz, and a lossy _preview.avi for viewing."""
    masked = np.where(custom_mask, raw_stack, raw_stack.min()).astype(np.float32)
    np.savez_compressed(path, frames=masked, masks=custom_mask,
                        meta=json.dumps(meta, default=str))
    # Lossy AVI preview only; analysis must use the .npz.
    fps = float(meta.get("real_fps") or meta.get("fps") or 20.0)
    h, w = stack.shape[1:]
    out = cv2.VideoWriter(path[:-4] + "_preview.avi", cv2.VideoWriter_fourcc(*"XVID"),
                          fps, (w, h), False)
    for f, m in zip(stack, custom_mask):
        out.write(np.where(m, f, 0).astype(np.uint8))
    out.release()


def load_masked_video(path):
    with np.load(path, allow_pickle=False) as data:
        frames, masks = data["frames"], data["masks"]
        meta = json.loads(str(data["meta"]))
    return frames, masks, meta


def write_profile_csvs(path, points_path, saved, xy_unit, z_unit):
    """Profile summary CSV and per-point CSV of the saved mask-editor items."""
    def num(v, nd=4):
        return "" if v is None or not np.isfinite(v) else f"{float(v):.{nd}f}"

    summary_hdr = ["id", "frame", "type",
            f"length_{xy_unit}",
            f"width_mean_{xy_unit}",
            f"width_std_{xy_unit}",
            f"height_mean_{z_unit}",
            f"height_max_{z_unit}",
            "n_pixels",
            f"persistence_length_{xy_unit}",
            f"persistence_length_min_{xy_unit}",
            f"persistence_length_max_{xy_unit}",
            "circularity", "tortuosity", "n_branches"]
    points_hdr = ["id", "frame", "type", f"distance_{xy_unit}",
                  f"height_{z_unit}", f"width_{xy_unit}"]
    nan = float("nan")

    with open(path, "w", newline="") as fs, open(points_path, "w", newline="") as fp:
        ws, wp = csv.writer(fs), csv.writer(fp)
        ws.writerow(summary_hdr)
        wp.writerow(points_hdr)
        for i, it in enumerate(saved):
            finite = np.any(np.isfinite(it["widths"]))
            ws.writerow([
                i, it["frame"], it["kind"],
                num(it["length"]), num(it["width"]),
                num(np.nanstd(it["widths"])) if finite else "",
                num(it["height"]), num(it["height_max"]),
                it.get("n_pixels", ""),
                num(it.get("persistence_length", nan)),
                num(it.get("lp_min", nan)), num(it.get("lp_max", nan)),
                num(it.get("circularity", nan)), num(it.get("tortuosity", nan)),
                len(it.get("branches", [])) if it["kind"] != "section" else "",
            ])
            widths = it["widths"] if it["kind"] != "section" else [None] * len(it["arc"])
            for a, h, wd in zip(it["arc"], it["heights"], widths):
                wp.writerow([i, it["frame"], it["kind"], num(a), num(h), num(wd)])


def write_msd_csvs(path, stem, u, tl, key, tracks, res_obj, res_tr, px_x, px_y, px_mean, source_text):
    """MSD results (path), per-track fits (_tracks.csv) and trajectories (_trajectories.csv)."""
    with open(stem + "_tracks.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "points", f"D_{u}2_per_{tl}", "alpha", f"sigma_{u}", "type"])
        for t, p in zip(tracks, res_obj["tracks"] if res_obj else []):
            w.writerow([t["id"], len(t["frames"]), p["D"], p["alpha"], p["sigma"], motion_type(p["alpha"])])
    with open(stem + "_trajectories.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "frame", "y_px", "x_px", f"y_{u}", f"x_{u}", f"area_{u}2", f"perimeter_{u}",
                    f"influence_area_{u}2", f"influence_perimeter_{u}", "centroid_source"])
        for t in tracks:
            for k, f in enumerate(t["frames"]):
                y, x = t[key][k]
                w.writerow([t["id"], f, y, x, y * px_y, x * px_x,
                            t["area"][k] * px_x * px_y, t["perim"][k] * px_mean,
                            t["iarea"][k] * px_x * px_y, t["iperim"][k] * px_mean,
                            source_text])
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["series", "lag_frames", f"tau_{tl}", f"msd_{u}2", f"sem_{u}2", "n_pairs"])
        for name, res in (("ensemble_objects", res_obj), ("ensemble_tracers", res_tr)):
            if res:
                for i, lag in enumerate(res["lags"]):
                    w.writerow([name, lag, res["tau"][i], res["ens"][i], res["sem"][i], res["cnt"][i]])
        if res_obj:
            for t, p in zip(tracks, res_obj["tracks"]):
                for i, lag in enumerate(res_obj["lags"]):
                    w.writerow([f"track_{t['id']}", lag, res_obj["tau"][i], p["msd"][i], "", p["cnt"][i]])


def write_polymer_track_csvs(base, result):
    """Segment tracks, motion decomposition and MSD CSVs of the selected-polymer tracker."""
    res = result
    pos, disp, scores = res["seg_pos"], res["seg_disp"], res["seg_scores"]
    status = res.get("seg_status")
    K, T, _ = pos.shape
    with open(base + "_segment_tracks.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["frame", "segment", "y_px", "x_px", "dy_px", "dx_px",
                         "match_score", "status"])
        for k in range(K):
            for f in range(T):
                point_status = status[k, f] if status is not None else (
                    "detected" if np.isfinite(pos[k, f]).all() else "missing")
                if point_status == "missing":
                    continue
                dy = dx = np.nan
                if f < T - 1 and np.isfinite(disp[k, f]).all():
                    dy, dx = disp[k, f]
                score = scores[k, f]
                writer.writerow([
                    f, k, pos[k, f, 0], pos[k, f, 1], dy, dx,
                    score if np.isfinite(score) else np.nan, point_status,
                ])
    dec = res["decomposition"]
    drows = [(f, dec["trans"][f, 0], dec["trans"][f, 1], dec["rot_deg"][f],
              dec["scale"][f], dec["resid_rms"][f], dec["n_seg"][f])
             for f in range(T - 1)]
    np.savetxt(base + "_motion_decomposition.csv", np.asarray(drows), delimiter=",",
               comments="", fmt="%.6f",
               header="step,trans_y_px,trans_x_px,rot_deg,scale,resid_rms_px,n_segments")
    sm, mw = res["msd_segments"], res["msd_whole"]
    msd_mat = np.column_stack([sm["tau"], mw["msd"][: len(sm["tau"])], sm["msd"].T])
    np.savetxt(base + "_msd.csv", msd_mat, delimiter=",", comments="", fmt="%.6f",
               header="tau_s,msd_whole," + ",".join(f"msd_seg{k}" for k in range(K)))
