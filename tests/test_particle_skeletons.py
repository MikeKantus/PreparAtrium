import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog

from preparatrium.core.movitrack import particle_vectors
from preparatrium.gui.movitrack.mask_editor import MaskEditorDialog
from preparatrium.gui.movitrack.movitrack_window import MoviTrackWindow, _particle_skeleton_figure


def test_track_snapshots_match_vector_data_and_include_per_track_frame_numbers(monkeypatch):
    a = np.array([[2., 2.], [2., 3.], [2., 4.], [2., 5.]])
    b = np.array([[20., 15.], [20., 16.], [20., 17.], [20., 18.]])
    first = a + (1, 2)
    last = first + (1, 2)
    per_frame = [
        [a],
        [first[::-1], b],
        [last, (b + (2, 0))[::-1]],
        [],
        [a],
    ]

    def details(mask, n_points, params):
        return [(particle_vectors.resample_polyline(skeleton, n_points), 3.0, skeleton.copy(), ())
                for skeleton in per_frame[int(mask)]]

    monkeypatch.setattr(particle_vectors, "_frame_particle_details", details)
    progress = []
    vectors, tracks = particle_vectors.particle_vector_map_with_tracks(range(5), 3, progress.append)
    assert progress == [1, 2, 3, 4, 5]
    assert [t.particle_id for t in tracks] == [1, 2]
    assert [(t.first_frame, t.last_frame) for t in tracks] == [(0, 2), (1, 2)]
    np.testing.assert_array_equal(tracks[0].first_skeleton, a)
    np.testing.assert_array_equal(tracks[0].last_skeleton, last)
    np.testing.assert_array_equal(tracks[1].last_skeleton, b + (2, 0))
    for track in tracks:
        rows = vectors[vectors[:, 0] == track.particle_id]
        np.testing.assert_allclose(rows[:, 1:3], track.first_points[:, ::-1])
        np.testing.assert_allclose(rows[:, 3:5], (track.last_points - track.first_points)[:, ::-1])
    np.testing.assert_array_equal(particle_vectors.particle_vector_map(range(5), 3), vectors)

    fig = _particle_skeleton_figure(tracks, np.zeros((32, 32), dtype=np.uint8))
    first_ax, last_ax = fig.axes
    for index, track in enumerate(tracks):
        first_line = first_ax.lines[2 * index]
        last_line = last_ax.lines[2 * index]
        np.testing.assert_array_equal(first_line.get_xdata(), track.first_skeleton[:, 1])
        np.testing.assert_array_equal(last_line.get_ydata(), track.last_skeleton[:, 0])
        np.testing.assert_array_equal(first_line.get_color(), last_line.get_color())
        assert f"frame {track.first_frame}" in first_ax.texts[index].get_text()
        assert f"frame {track.last_frame}" in last_ax.texts[index].get_text()
    assert not np.array_equal(first_ax.lines[0].get_color(), first_ax.lines[2].get_color())


def test_skeleton_button_uses_latest_tracking_result_and_invalidates_on_mask_change(monkeypatch):
    app = QApplication.instance() or QApplication([])
    window = MoviTrackWindow(np.zeros((3, 32, 32), dtype=np.uint8))
    window._skeleton_params = particle_vectors.SkeletonDetectionParams(1, 1, True)
    masks = np.zeros((3, 32, 32), dtype=bool)
    for i in range(3):
        masks[i, 10 + i, 5 + i:18 + i] = True
    assert not window.btn_show_particle_skeletons.isEnabled()
    window._set_custom_mask(masks)
    opened = []
    window.track_polymer = lambda **kwargs: opened.append(kwargs)
    window.compute_particle_vectors()
    assert opened == [{"particle_mode": True, "modal": False}]
    assert window.btn_show_particle_skeletons.isEnabled()
    assert window._particle_tracks

    seen = []
    monkeypatch.setattr(QDialog, "exec", lambda dialog: seen.append(dialog.windowTitle()) or 0)
    window.btn_show_particle_skeletons.click()
    assert seen == ["Particle skeletons"]
    window.compute_heatmap(False)
    assert window.btn_show_particle_skeletons.isEnabled()
    window._set_custom_mask(masks)
    assert not window.btn_show_particle_skeletons.isEnabled()
    assert window._particle_tracks == []
    assert not window.btn_export_particle_vectors.isEnabled()
    assert window.vector_data is None
    window.close()
    app.processEvents()


def test_untracked_particles_do_not_produce_snapshots(monkeypatch):
    skeleton = np.array([[2., 2.], [2., 3.]])
    monkeypatch.setattr(particle_vectors, "_frame_particle_details",
                        lambda mask, n, params: [(skeleton, 1, skeleton, ())] if mask == 0 else [])
    vectors, tracks = particle_vectors.particle_vector_map_with_tracks(range(2), 2)
    assert vectors.shape == (0, 5)
    assert not tracks


@pytest.mark.parametrize("min_length,min_width,branching,expected", [
    (5, 1, False, 3), (30, 1, False, 0), (5, 5, True, 0),
])
def test_tracking_applies_detection_thresholds(min_length, min_width, branching, expected):
    masks = np.zeros((2, 32, 32), dtype=bool)
    masks[0, 10, 5:18] = True
    masks[1, 11, 6:19] = True
    params = particle_vectors.SkeletonDetectionParams(min_length, min_width, branching)
    vectors, tracks = particle_vectors.particle_vector_map_with_tracks(masks, params=params)
    assert len(vectors) == expected
    assert len(tracks) == (1 if expected else 0)


def test_editor_applied_settings_are_used_restored_and_saved(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    masks = np.zeros((2, 32, 32), dtype=bool)
    masks[0, 10, 5:18] = True
    masks[1, 11, 6:19] = True
    window = MoviTrackWindow(np.zeros_like(masks, dtype=np.uint8))
    window._set_custom_mask(masks)
    seen = []

    def apply_editor(dialog):
        seen.append(dialog.skeleton_detection_params())
        dialog.sp_minlen.setValue(5)
        dialog.sp_minw.setValue(1)
        dialog.check_branch.setChecked(False)
        dialog._apply_mask()
        return 0

    monkeypatch.setattr(MaskEditorDialog, "exec", apply_editor)
    window.edit_mask()
    expected = particle_vectors.SkeletonDetectionParams(5, 1, False)
    assert window._skeleton_params == expected
    assert seen == [particle_vectors.SkeletonDetectionParams()]
    window.compute_particle_vectors()
    assert len(window._particle_tracks) == 1
    monkeypatch.setattr(MaskEditorDialog, "exec",
                        lambda dialog: seen.append(dialog.skeleton_detection_params()) or 0)
    window.edit_mask()
    assert seen[-1] == expected
    path = tmp_path / "masked.npz"
    monkeypatch.setattr("preparatrium.gui.movitrack.masks_panel.save_dialog", lambda *args: (str(path), ""))
    window.save_masked_video()
    loaded = MoviTrackWindow(np.zeros_like(masks, dtype=np.uint8))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    loaded.load_masked_video()
    assert loaded._skeleton_params == expected
    loaded.compute_particle_vectors()
    np.testing.assert_array_equal(window.vector_data, loaded.vector_data)
    loaded.close()
    window.close()
    app.processEvents()


def test_editor_cancel_does_not_change_applied_settings(monkeypatch):
    app = QApplication.instance() or QApplication([])
    window = MoviTrackWindow(np.zeros((2, 8, 8), dtype=np.uint8))
    window._set_custom_mask(np.ones((2, 8, 8), dtype=bool))

    def cancel(dialog):
        dialog.sp_minlen.setValue(10)
        return 0

    monkeypatch.setattr(MaskEditorDialog, "exec", cancel)
    window.edit_mask()
    assert window._skeleton_params == particle_vectors.SkeletonDetectionParams()
    window.close()
    app.processEvents()


def test_branch_settings_reach_detector_and_view(monkeypatch):
    a = np.array([[1., 1.], [1., 2.], [1., 3.]])
    branch = np.array([[1., 2.], [2., 2.]])
    calls = []

    def detect(mask, **kwargs):
        calls.append(kwargs)
        return [{"centerline": a + int(mask[0, 0]), "length": 2,
                 "branches": [branch + int(mask[0, 0])] if kwargs["allow_branching"] else []}]

    monkeypatch.setattr(particle_vectors, "detect_polymers_from_skeleton", detect)
    params = particle_vectors.SkeletonDetectionParams(7, 3, True)
    vectors, tracks = particle_vectors.particle_vector_map_with_tracks(
        [np.zeros((2, 2)), np.ones((2, 2))], params=params)
    assert calls == [dict(min_length_px=7, min_width_px=3, allow_branching=True)] * 2
    assert len(vectors) == 3
    np.testing.assert_array_equal(tracks[0].first_branches[0], branch)
    fig = _particle_skeleton_figure(tracks, np.zeros((5, 5)))
    assert fig.axes[0].lines[1].get_linestyle() == "--"


def test_selected_polymer_mask_applies_editor_parameters(monkeypatch):
    app = QApplication.instance() or QApplication([])
    window = MoviTrackWindow(np.zeros((2, 32, 32), dtype=np.uint8))
    window._set_custom_mask(np.ones((2, 32, 32), dtype=bool))

    def apply_selected(dialog):
        dialog.sp_minlen.setValue(9)
        dialog.sp_minw.setValue(3)
        dialog.check_branch.setChecked(False)
        dialog.items = [{"kind": "manual", "frame": 0, "centerline": np.array([[5, 5], [5, 15]]),
                         "branches": [], "widths": np.array([4.0])}]
        dialog._selected_rows = lambda: [0]
        dialog._apply_selected_as_mask()
        return 0

    monkeypatch.setattr(MaskEditorDialog, "exec", apply_selected)
    window.edit_mask()
    assert window._skeleton_params == particle_vectors.SkeletonDetectionParams(9, 3, False)
    assert window.custom_mask[0].any()
    assert not window.custom_mask[1].any()
    window.close()
    app.processEvents()


def test_legacy_and_invalid_saved_settings(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    window = MoviTrackWindow(np.zeros((2, 8, 8), dtype=np.uint8))
    path = tmp_path / "masked.npz"
    frames = np.ones((2, 8, 8), dtype=np.float32)
    masks = np.ones_like(frames, dtype=bool)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    np.savez_compressed(path, frames=frames, masks=masks, meta="{}")
    window.load_masked_video()
    assert window._skeleton_params == particle_vectors.SkeletonDetectionParams()
    assert "default settings" in window.status_label.text()
    previous = window.raw_stack
    np.savez_compressed(path, frames=frames, masks=masks,
                        meta='{"particle_skeleton_params":{"min_length_px": 0}}')
    window.load_masked_video()
    assert window.raw_stack is previous
    assert "invalid skeleton detection parameters" in window.status_label.text()
    window.close()
    app.processEvents()
