"""Mean squared displacement: per-track MSD, fits, motion type and analysis.

Moved unchanged from preparatrium.core.msd_tools during the reorganization.
"""
import numpy as np
from preparatrium.core.movitrack.tracking import common_drift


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
