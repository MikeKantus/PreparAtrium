import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import pytest

from preparatrium.core.polymers.segment_motion import (
    analyze_selected_polymer,
    motion_decomposition,
    quiver_vectors,
    interpolate_track_positions,
    segment_displacements,
    segment_masks,
    segment_msd,
    split_centerline,
    track_segments,
)
from preparatrium.core.polymers.object_tracking import (
    centerline_of,
    select_component,
    track_selected_object,
)
from preparatrium.core.polymers.skeleton import draw_centerline_mask
from preparatrium.core.polymers.measurements import polyline_length

T, H, W = 25, 96, 96
GAP = (12, 14)
BEND_START = 10
BEND_DEG_PER_FRAME = 3.0
DX_PER_FRAME = 1.0


def _centerline(f):
    ys = np.linspace(15, 75, 61)
    xs = np.full_like(ys, 20.0 + f * DX_PER_FRAME)
    pts = np.column_stack([ys, xs])
    if f >= BEND_START:
        joint = np.array([45.0, 20.0 + f * DX_PER_FRAME])
        ang = np.radians((f - BEND_START) * BEND_DEG_PER_FRAME)
        top = ys < 45.0
        rel = pts[top] - joint
        c, s = np.cos(ang), np.sin(ang)
        rot = np.column_stack([c * rel[:, 0] - s * rel[:, 1],
                               s * rel[:, 0] + c * rel[:, 1]])
        pts[top] = joint + rot
    return pts


def _make_stack(seed=0):
    rng = np.random.default_rng(seed)
    frames = np.zeros((T, H, W), dtype=np.float32)
    masks = np.zeros((T, H, W), dtype=bool)
    for f in range(T):
        noise = rng.normal(0.0, 0.05, size=(H, W)).astype(np.float32)
        if GAP[0] <= f <= GAP[1]:
            frames[f] = noise
            continue
        m = draw_centerline_mask((H, W), _centerline(f), width=3)
        masks[f] = m
        frames[f] = noise + 5.0 * m
    return frames, masks


@pytest.fixture(scope="module")
def data():
    return _make_stack()


def test_select_component_by_seed_and_point(data):
    _, masks = data
    comp, lab = select_component(masks[0], seed_mask=masks[0])
    assert lab > 0 and comp.sum() == pytest.approx(masks[0].sum(), rel=0.05)
    ys, xs = np.nonzero(masks[0])
    comp2, _ = select_component(masks[0], point=(ys[0], xs[0]))
    assert comp2.sum() == comp.sum()
    with pytest.raises(ValueError):
        select_component(masks[0], point=(2, 2))


def test_track_selected_object_handles_temporary_disappearance(data):
    _, masks = data
    obj = track_selected_object(masks, masks[0], seed_frame=0, max_disp=8.0, max_gap=5)
    assert obj is not None
    expected_present = np.ones(T, bool)
    expected_present[GAP[0]:GAP[1] + 1] = False
    assert np.array_equal(obj["present"], expected_present)
    assert obj["gaps"] == [GAP]
    p = obj["pos"]
    ok = obj["present"]
    steps = np.diff(p[:, 1][ok & np.roll(ok, -1)][:-1]) if False else None
    consec = [f for f in range(T - 1) if ok[f] and ok[f + 1] and f + 1 < BEND_START]
    dx = [p[f + 1, 1] - p[f, 1] for f in consec]
    assert np.mean(dx) == pytest.approx(DX_PER_FRAME, abs=0.3)


def test_track_selected_object_stops_on_permanent_loss(data):
    _, masks = data
    masks2 = masks.copy()
    masks2[20:] = False
    obj = track_selected_object(masks2, masks2[0], seed_frame=0, max_disp=8.0, max_gap=3)
    assert obj["present"][19]
    assert not obj["present"][20:].any()


def test_split_centerline_tiles_and_preserves_length():
    pts = _centerline(0)
    splits = split_centerline(pts, n_segments=6)
    assert len(splits) == 6
    assert splits[0][0] == 0 and splits[-1][1] == len(pts)
    total = sum(polyline_length(pts[i0:i1]) for i0, i1 in splits)
    assert total == pytest.approx(polyline_length(pts), abs=1.0)
    splits2 = split_centerline(pts, segment_length_px=10.0)
    assert len(splits2) == int(np.ceil(polyline_length(pts) / 10.0))


def test_segment_masks_cover_centerline(data):
    _, masks = data
    cl = centerline_of(masks[0])
    assert cl is not None and len(cl) >= 10
    splits = split_centerline(cl, n_segments=6)
    seg_m = segment_masks((H, W), cl, splits, width=3)
    assert seg_m.shape == (6, H, W)
    union = seg_m.any(axis=0)
    ref = draw_centerline_mask((H, W), cl, width=3)
    inter = (union & ref).sum()
    assert inter / ref.sum() > 0.9


def test_track_segments_follows_translation_and_gaps(data):
    frames, masks = data
    cl = centerline_of(masks[0])
    splits = split_centerline(cl, n_segments=6)
    seg_m = segment_masks((H, W), cl, splits, width=3)
    obj = track_selected_object(masks, masks[0], seed_frame=0, max_disp=8.0, max_gap=5)
    pos, scores = track_segments(frames, seg_m, ref_frame=0, obj_track=obj,
                                 search_radius=20, max_gap=5, min_score=0.3)
    assert pos.shape == (6, T, 2)
    assert not np.isfinite(pos[:, GAP[0]:GAP[1] + 1]).any()
    mid = 2
    dx = np.diff(pos[mid, :, 1])
    early = dx[:BEND_START - 1]
    early = early[np.isfinite(early)]
    assert np.mean(early) == pytest.approx(DX_PER_FRAME, abs=0.4)


def test_motion_decomposition_translation_then_deformation():
    frames, masks = _make_stack()
    cl = centerline_of(masks[0])
    splits = split_centerline(cl, n_segments=6)
    seg_m = segment_masks((H, W), cl, splits, width=3)
    obj = track_selected_object(masks, masks[0], seed_frame=0, max_disp=8.0, max_gap=5)
    pos, _ = track_segments(frames, seg_m, ref_frame=0, obj_track=obj,
                            search_radius=20, max_gap=5, min_score=0.3)
    decomp = motion_decomposition(pos)
    early = slice(0, BEND_START - 2)
    assert np.nanmean(decomp["trans"][early, 1]) == pytest.approx(DX_PER_FRAME, abs=0.4)
    assert np.nanmean(np.abs(decomp["rot_deg"][early])) < 5.0
    assert np.nanmean(decomp["resid_rms"][early]) < 1.0
    late = np.isfinite(decomp["resid_rms"][BEND_START + 3:])
    if late.any():
        assert np.nanmean(decomp["resid_rms"][BEND_START + 3:][late]) > \
            np.nanmean(decomp["resid_rms"][early])


def test_segment_displacements_and_quiver():
    pos = np.full((3, 5, 2), np.nan)
    for k in range(3):
        pos[k, :, 0] = 10 + k
        pos[k, :, 1] = np.arange(5) + k
    pos[0, 2] = np.nan
    d = segment_displacements(pos)
    assert d.shape == (3, 4, 2)
    assert np.isfinite(d[1]).all()
    assert not np.isfinite(d[0, 1:3]).any()
    q = quiver_vectors(pos, d)
    assert q.shape[1] == 4
    assert not np.isnan(q).any()


def test_interpolate_track_positions_marks_only_internal_gaps():
    pos = np.full((2, 6, 2), np.nan)
    pos[0, 1] = (10, 20)
    pos[0, 3] = (14, 24)
    pos[0, 5] = (18, 28)
    pos[1, 0] = (30, 40)
    pos[1, 2] = (32, 42)

    filled, status = interpolate_track_positions(pos)

    np.testing.assert_allclose(filled[0, 1:6], [
        (10, 20), (12, 22), (14, 24), (16, 26), (18, 28)])
    assert status[0].tolist() == [
        "missing", "detected", "interpolated", "detected", "interpolated", "detected"]
    assert status[1].tolist() == [
        "detected", "interpolated", "detected", "missing", "missing", "missing"]
    assert np.isnan(filled[0, 0]).all()
    assert np.isnan(filled[1, 3:]).all()


def test_track_segments_rejects_a_large_jump_for_later_interpolation():
    frames = np.zeros((3, 36, 36), dtype=np.float32)
    frames[0, 8:13, 13:18] = 5.0
    frames[1, 18:23, 23:28] = 5.0
    frames[2, 9:14, 14:19] = 5.0
    seed = frames[0] > 0

    raw, _ = track_segments(
        frames, seed[None], search_radius=20, max_gap=2, min_score=0.9,
        max_step=3.0)
    filled, status = interpolate_track_positions(raw)

    assert np.isnan(raw[0, 1]).all()
    assert np.isfinite(filled[0, 1]).all()
    assert status[0, 1] == "interpolated"
    np.testing.assert_allclose(filled[0, 1], (filled[0, 0] + filled[0, 2]) / 2)


def test_segment_msd_ballistic_translation():
    pos = np.zeros((4, 20, 2))
    for k in range(4):
        pos[k, :, 0] = 5 + k
        pos[k, :, 1] = np.arange(20) * 1.0
    res = segment_msd(pos, max_lag=8, px_x=1.0, px_y=1.0, dt=0.1)
    assert res["msd"].shape == (4, 8)
    assert np.nanmean(res["msd"][:, 0]) == pytest.approx(1.0, abs=0.2)
    assert res["alpha"] == pytest.approx(2.0, abs=0.4)


def test_analyze_selected_polymer_end_to_end(data):
    frames, masks = data
    res = analyze_selected_polymer(frames, masks, masks[0], seed_frame=0, n_segments=6,
                                   max_disp=8.0, max_gap=5, search_radius=20,
                                   min_score=0.3, px_x=1.0, px_y=1.0, dt=0.1)
    for key in ("object", "centerline", "splits", "segment_masks", "seg_pos", "seg_scores",
                "seg_disp", "decomposition", "quiver", "msd_whole", "msd_segments"):
        assert key in res
    assert res["seg_pos"].shape == (6, T, 2)
    assert res["object"]["gaps"] == [GAP]
    assert np.nanmean(res["msd_whole"]["msd"][:3]) >= 0.5
    assert np.isfinite(res["msd_segments"]["ens"]).any()
    assert res["quiver"].shape[1] == 4


def _bar(x, y0=15, y1=75, n=61):
    cl = np.column_stack([np.linspace(y0, y1, n), np.full(n, float(x))])
    return draw_centerline_mask((H, W), cl, width=3)


def test_object_confirm_disambiguates_two_polymers():
    masks = np.zeros((3, H, W), dtype=bool)
    masks[0] = _bar(20)
    masks[1] = _bar(14) | _bar(26)
    masks[2] = _bar(27)
    calls = []

    def confirm(frame, kind, candidates, last_pos=None, segment=None):
        calls.append((frame, kind, len(candidates)))
        return int(np.argmax([c["pos"][1] for c in candidates]))

    obj = track_selected_object(masks, masks[0], seed_frame=0, max_disp=10.0, max_gap=2,
                                confirm_fn=confirm)
    assert obj is not None
    assert calls and calls[0][0] == 1 and calls[0][1] == "object"
    assert obj["pos"][1][1] == pytest.approx(26.0, abs=1.5)
    assert obj["present"][2]


def test_object_confirm_none_marks_gap_and_stops():
    masks = np.zeros((3, H, W), dtype=bool)
    masks[0] = _bar(20)
    masks[1] = _bar(14) | _bar(26)
    masks[2] = _bar(27)
    obj = track_selected_object(masks, masks[0], seed_frame=0, max_disp=10.0, max_gap=0,
                                confirm_fn=lambda **kw: None)
    assert obj["present"].tolist() == [True, False, False]


def test_segment_confirm_on_low_score(data):
    frames, masks = data
    rng = np.random.default_rng(7)
    frames2 = frames.copy()
    frames2[5] = (frames[5] + rng.normal(0.0, 6.0, size=(H, W))).astype(np.float32)
    cl = centerline_of(masks[0])
    splits = split_centerline(cl, n_segments=4)
    seg_m = segment_masks((H, W), cl, splits, width=3)
    obj = track_selected_object(masks, masks[0], seed_frame=0, max_disp=8.0, max_gap=5)
    pos_auto, scores_auto = track_segments(frames2, seg_m, ref_frame=0, obj_track=obj,
                                           search_radius=20, max_gap=5, min_score=0.5)
    assert np.isnan(pos_auto[:, 5]).all()
    assert scores_auto[:, 5].max() < 0.5
    seen = []

    def confirm(frame, kind, candidates, last_pos=None, segment=None):
        seen.append((frame, kind, segment))
        return 0

    pos_cf, _ = track_segments(frames2, seg_m, ref_frame=0, obj_track=obj,
                               search_radius=20, max_gap=5, min_score=0.5, confirm_fn=confirm,
                               uncertain_band=0.25)
    assert seen and all(k == "segment" for _, k, _ in seen)
    assert np.isfinite(pos_cf[:, 5]).all()
