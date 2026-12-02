import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import pytest

from preparatrium.core.analyticum import (
    KIND_MSD, KIND_MSD_TRACKS, KIND_TRAJECTORIES, KIND_VECTORS,
    circular_stats_deg, detect_kind, load_csv, load_many, stats_table, summarize,
    vector_stats,
)

VEC_HEADER = "particle_id,x_px,y_px,dx_px,dy_px,magnitude_px,magnitude_nm,angle_deg_clockwise_from_right"
VEC_HEADER_OLD = "x_px,y_px,dx_px,dy_px,magnitude_px,magnitude_nm,angle_deg_clockwise_from_right"


def _write(tmp_path, name, header, rows):
    p = tmp_path / name
    with open(p, "w") as fh:
        fh.write(header + "\n")
        for r in rows:
            fh.write(",".join(str(v) for v in r) + "\n")
    return str(p)


def _vec_rows():
    # displacements (1,0),(1,0),(0,1),(0,1) -> angles 0,0,90,90; |v|=1; |v|_nm=2
    return [
        (1, 10, 10, 1, 0, 1, 2, 0),
        (1, 20, 10, 1, 0, 1, 2, 0),
        (2, 10, 20, 0, 1, 1, 2, 90),
        (2, 20, 20, 0, 1, 1, 2, 90),
    ]


def test_detect_kinds():
    assert detect_kind(VEC_HEADER.split(",")) == KIND_VECTORS
    assert detect_kind(VEC_HEADER_OLD.split(",")) == KIND_VECTORS
    assert detect_kind("x_px,y_px,dx_px,dy_px".split(",")) == KIND_VECTORS
    assert detect_kind("series,lag_frames,tau_s,msd_nm2,sem_nm2,n_pairs".split(",")) == KIND_MSD
    assert detect_kind("id,points,D_nm2_per_s,alpha,sigma_nm,type".split(",")) == KIND_MSD_TRACKS
    assert detect_kind("id,frame,y_px,x_px".split(",")) == KIND_TRAJECTORIES
    with pytest.raises(ValueError):
        detect_kind("foo,bar".split(","))


def test_vector_stats_new_and_old_header(tmp_path):
    p = _write(tmp_path, "vectors.csv", VEC_HEADER, _vec_rows())
    lc = load_csv(p)
    assert lc.kind == KIND_VECTORS and lc.name == "vectors"
    st = vector_stats(lc)
    assert st["n"] == 4
    assert st["mag_px_mean"] == pytest.approx(1.0)
    assert st["mag_nm_mean"] == pytest.approx(2.0)
    assert st["angle_mean_deg"] == pytest.approx(45.0, abs=1e-6)
    assert st["angle_R"] == pytest.approx(1 / np.sqrt(2), abs=1e-6)
    assert st["dx_mean_px"] == pytest.approx(0.5)
    assert st["dy_mean_px"] == pytest.approx(0.5)
    assert st["net_mag_px"] == pytest.approx(np.sqrt(0.5), abs=1e-6)
    assert lc.source_dir == str(tmp_path)

    rows_old = [(10, 10, 1, 0, 1, 2, 0), (20, 10, 0, 1, 1, 2, 90)]
    p2 = _write(tmp_path, "old.csv", VEC_HEADER_OLD, rows_old)
    st2 = vector_stats(load_csv(p2))
    assert st2["n"] == 2 and st2["angle_mean_deg"] == pytest.approx(45.0, abs=1e-6)

    rows_bare = [(10, 10, 3, 4)]
    p3 = _write(tmp_path, "bare.csv", "x_px,y_px,dx_px,dy_px", rows_bare)
    st3 = vector_stats(load_csv(p3))
    assert st3["mag_px_mean"] == pytest.approx(5.0)
    assert st3["angle_mean_deg"] == pytest.approx(np.degrees(np.arctan2(4, 3)), abs=1e-6)


def test_circular_stats_deg():
    mean, R = circular_stats_deg([0, 90, 180, 270])
    assert R == pytest.approx(0.0, abs=1e-9)
    mean2, R2 = circular_stats_deg([350, 10])
    assert mean2 == pytest.approx(0.0, abs=1e-6)
    assert R2 == pytest.approx(np.cos(np.radians(10)), abs=1e-9)
    mean3, R3 = circular_stats_deg([0, 360])
    assert mean3 == pytest.approx(0.0, abs=1e-6)
    assert R3 == pytest.approx(1.0, abs=1e-9)


def test_msd_stats(tmp_path):
    D = 2.0
    lags = [1, 2, 4, 8]
    rows = []
    for name in ("ensemble_objects", "ensemble_tracers"):
        for lag in lags:
            tau = lag * 0.1
            rows.append((name, lag, tau, 4 * D * tau, 0.01, 10))
    p = _write(tmp_path, "exp_msd.csv",
               "series,lag_frames,tau_s,msd_nm2,sem_nm2,n_pairs", rows)
    lc = load_csv(p)
    assert lc.kind == KIND_MSD
    kind, st = summarize(lc)
    assert kind == KIND_MSD
    assert set(st) == {"ensemble_objects", "ensemble_tracers"}
    for s in st.values():
        assert s["alpha"] == pytest.approx(1.0, abs=0.05)
        assert s["msd_last"] == pytest.approx(4 * D * 0.8)
        assert s["n_lags"] == 4


def test_msd_tracks_and_trajectories(tmp_path):
    p = _write(tmp_path, "exp_msd_tracks.csv",
               "id,points,D_nm2_per_s,alpha,sigma_nm,type",
               [(1, 10, 2.0, 1.0, 0.1, "normal"), (2, 8, 4.0, 0.9, 0.2, "sub")])
    lc = load_csv(p)
    assert lc.kind == KIND_MSD_TRACKS
    _, st = summarize(lc)
    assert st["n_tracks"] == 2
    assert st["D_mean"] == pytest.approx(3.0)
    assert st["alpha_mean"] == pytest.approx(0.95)
    assert st["type_counts"] == {"normal": 1, "sub": 1}

    p2 = _write(tmp_path, "exp_msd_trajectories.csv",
                "id,frame,y_px,x_px", [(1, 0, 5, 5), (1, 1, 6, 5), (2, 0, 9, 9)])
    _, st2 = summarize(load_csv(p2))
    assert st2["n_tracks"] == 2 and st2["n_points"] == 3


def test_load_many_and_stats_table_keep_source(tmp_path):
    p1 = _write(tmp_path, "a_vectors.csv", VEC_HEADER, _vec_rows())
    p2 = _write(tmp_path, "b_msd_tracks.csv",
                "id,points,D_nm2_per_s,alpha,sigma_nm,type", [(1, 5, 1.5, 1.1, 0.1, "normal")])
    p3 = _write(tmp_path, "junk.csv", "foo,bar", [(1, 2)])
    loaded, errors = load_many([p1, p2, p3])
    assert len(loaded) == 2 and len(errors) == 1
    rows = stats_table(loaded)
    assert all(r["path"] for r in rows)
    assert {r["kind"] for r in rows} == {KIND_VECTORS, KIND_MSD_TRACKS}
    assert any(r["name"] == "a_vectors" and r["n"] == 4 for r in rows)
