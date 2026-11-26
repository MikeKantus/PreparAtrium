"""Analyticum core: load exported CSVs (vector fields, particle vectors, MSD results)
and compute per-file statistics, always keeping the source path of each file.

Recognized headers (first line):
- vectors:      [particle_id,] x_px, y_px, dx_px, dy_px, magnitude_px, magnitude_nm, angle_deg_clockwise_from_right
- msd:          series, lag_frames, tau_*, msd_*, sem_*, n_pairs
- msd_tracks:   id, points, D_*, alpha, sigma_*, type
- trajectories: id, frame, y_px, x_px, ...
"""
import csv
import os
from dataclasses import dataclass, field

import numpy as np

KIND_VECTORS = "vectors"
KIND_MSD = "msd"
KIND_MSD_TRACKS = "msd_tracks"
KIND_TRAJECTORIES = "trajectories"


@dataclass
class LoadedCSV:
    path: str
    name: str
    kind: str
    header: list
    rows: list = field(default_factory=list)

    @property
    def source_dir(self):
        return os.path.dirname(os.path.abspath(self.path))

    def _col_index(self, name):
        low = [c.lower() for c in self.header]
        return low.index(name.lower())

    def column(self, name):
        """Numeric column as float array; non-numeric/missing -> NaN."""
        i = self._col_index(name)
        out = []
        for row in self.rows:
            try:
                out.append(float(row[i]))
            except (ValueError, IndexError):
                out.append(np.nan)
        return np.asarray(out, dtype=float)

    def raw_column(self, name):
        i = self._col_index(name)
        return [row[i] if i < len(row) else "" for row in self.rows]

    def find_column(self, prefix):
        low = [c.lower() for c in self.header]
        for j, c in enumerate(low):
            if c.startswith(prefix.lower()):
                return self.header[j]
        return None


def _read_header(path):
    with open(path, newline="") as fh:
        first = fh.readline().strip()
    return [c.strip() for c in first.split(",") if c.strip()]


def detect_kind(header):
    h = [c.lower() for c in header]
    if h[:2] == ["series", "lag_frames"]:
        return KIND_MSD
    if h[:2] == ["id", "points"]:
        return KIND_MSD_TRACKS
    if h[:2] == ["id", "frame"]:
        return KIND_TRAJECTORIES
    if "dx_px" in h and "dy_px" in h:
        return KIND_VECTORS
    raise ValueError(f"Unrecognized CSV header: {header}")


def load_csv(path):
    header = _read_header(path)
    kind = detect_kind(header)
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        next(reader, None)
        rows = [row for row in reader if row]
    name = os.path.splitext(os.path.basename(path))[0]
    return LoadedCSV(path=os.path.abspath(path), name=name, kind=kind, header=header, rows=rows)


def load_many(paths):
    loaded, errors = [], []
    for p in paths:
        try:
            loaded.append(load_csv(p))
        except Exception as exc:
            errors.append((p, str(exc)))
    return loaded, errors


def circular_stats_deg(angles_deg):
    """Circular mean (deg, 0-360) and mean resultant length R of angles in degrees."""
    a = np.deg2rad(np.asarray(angles_deg, dtype=float))
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return np.nan, np.nan
    C, S = float(np.cos(a).mean()), float(np.sin(a).mean())
    mean = float(np.rad2deg(np.arctan2(S, C)) % 360.0)
    if mean >= 360.0:
        mean = 0.0
    return mean, float(np.hypot(C, S))


def _mag_angle(lc):
    h = [c.lower() for c in lc.header]
    dx = lc.column("dx_px")
    dy = lc.column("dy_px")
    mag = lc.column("magnitude_px") if "magnitude_px" in h else np.hypot(dx, dy)
    if "angle_deg_clockwise_from_right" in h:
        ang = lc.column("angle_deg_clockwise_from_right")
    else:
        ang = np.degrees(np.arctan2(dy, dx)) % 360.0
    mag_nm = lc.column("magnitude_nm") if "magnitude_nm" in h else np.full(len(mag), np.nan)
    return dx, dy, mag, mag_nm, ang


def vector_stats(lc):
    """Stats for a vector-field / particle-vector CSV."""
    dx, dy, mag, mag_nm, ang = _mag_angle(lc)
    finite = np.isfinite(mag)
    mean_ang, R = circular_stats_deg(ang)
    mx, my = float(np.nanmean(dx)), float(np.nanmean(dy))
    return {
        "n": int(len(mag)),
        "mag_px_mean": float(np.nanmean(mag)) if finite.any() else np.nan,
        "mag_px_median": float(np.nanmedian(mag)) if finite.any() else np.nan,
        "mag_px_std": float(np.nanstd(mag)) if finite.any() else np.nan,
        "mag_px_min": float(np.nanmin(mag)) if finite.any() else np.nan,
        "mag_px_max": float(np.nanmax(mag)) if finite.any() else np.nan,
        "mag_nm_mean": float(np.nanmean(mag_nm)) if np.isfinite(mag_nm).any() else np.nan,
        "angle_mean_deg": mean_ang,
        "angle_R": R,
        "dx_mean_px": mx,
        "dy_mean_px": my,
        "net_mag_px": float(np.hypot(mx, my)),
    }


def msd_stats(lc):
    """Per-series MSD summary: n lags, alpha (log-log slope), last-lag MSD and SEM."""
    series_col = lc.raw_column("series")
    tau_col = lc.find_column("tau_") or "lag_frames"
    msd_col = lc.find_column("msd_")
    sem_col = lc.find_column("sem_")
    tau = lc.column(tau_col)
    msd = lc.column(msd_col) if msd_col else np.full(len(tau), np.nan)
    sem = lc.column(sem_col) if sem_col else np.full(len(tau), np.nan)
    out = {}
    for name in dict.fromkeys(series_col):
        sel = np.array([s == name for s in series_col])
        t, m = tau[sel], msd[sel]
        ok = np.isfinite(t) & np.isfinite(m) & (t > 0) & (m > 0)
        alpha = np.nan
        if ok.sum() >= 3:
            alpha = float(np.polyfit(np.log(t[ok]), np.log(m[ok]), 1)[0])
        out[name] = {
            "n_lags": int(sel.sum()),
            "alpha": alpha,
            "msd_last": float(m[np.isfinite(m)][-1]) if np.isfinite(m).any() else np.nan,
            "sem_last": float(sem[np.isfinite(sem)][-1]) if np.isfinite(sem).any() else np.nan,
            "tau_last": float(t[np.isfinite(t)][-1]) if np.isfinite(t).any() else np.nan,
        }
    return out


def msd_tracks_stats(lc):
    """Summary of per-track MSD fits (D, alpha, sigma) and motion-type counts."""
    d_col = lc.find_column("d_")
    a_col = lc.find_column("alpha")
    s_col = lc.find_column("sigma_")
    D = lc.column(d_col) if d_col else np.full(len(lc.rows), np.nan)
    alpha = lc.column(a_col) if a_col else np.full(len(lc.rows), np.nan)
    sigma = lc.column(s_col) if s_col else np.full(len(lc.rows), np.nan)
    types = lc.raw_column("type") if "type" in [c.lower() for c in lc.header] else []
    type_counts = {t: types.count(t) for t in set(types)}
    fin = np.isfinite(D)
    return {
        "n_tracks": int(len(lc.rows)),
        "D_mean": float(np.nanmean(D)) if fin.any() else np.nan,
        "D_median": float(np.nanmedian(D)) if fin.any() else np.nan,
        "D_std": float(np.nanstd(D)) if fin.any() else np.nan,
        "alpha_mean": float(np.nanmean(alpha)) if np.isfinite(alpha).any() else np.nan,
        "alpha_median": float(np.nanmedian(alpha)) if np.isfinite(alpha).any() else np.nan,
        "sigma_mean": float(np.nanmean(sigma)) if np.isfinite(sigma).any() else np.nan,
        "type_counts": type_counts,
    }


def trajectories_stats(lc):
    ids = lc.raw_column("id")
    return {"n_points": int(len(lc.rows)), "n_tracks": len(set(ids))}


def summarize(lc):
    """Dispatch stats by kind. Returns (kind, stats_dict)."""
    if lc.kind == KIND_VECTORS:
        return lc.kind, vector_stats(lc)
    if lc.kind == KIND_MSD:
        return lc.kind, msd_stats(lc)
    if lc.kind == KIND_MSD_TRACKS:
        return lc.kind, msd_tracks_stats(lc)
    return lc.kind, trajectories_stats(lc)


def stats_table(loaded):
    """Flat rows (dicts) for a list of LoadedCSV: one row per file (vectors/tracks) or
    per MSD series, always including name/path/kind so the source is never lost."""
    rows = []
    for lc in loaded:
        kind, st = summarize(lc)
        if kind == KIND_MSD:
            for series, s in st.items():
                rows.append({"name": lc.name, "path": lc.path, "kind": kind,
                             "series": series, **s})
        else:
            rows.append({"name": lc.name, "path": lc.path, "kind": kind, **st})
    return rows
