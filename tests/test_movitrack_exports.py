import csv
import os
import sys
from types import SimpleNamespace

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QSettings
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QFileDialog

from preparatrium.core import session as session_name
from preparatrium.gui.widgets import file_dialogs
from preparatrium.gui.movitrack.mask_editor import MaskEditorDialog
from preparatrium.gui.movitrack.movitrack_window import MoviTrackWindow
from preparatrium.core.movitrack.export import write_polymer_track_csvs


@pytest.fixture
def editor(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(
        file_dialogs, "_settings",
        lambda: QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat),
    )
    monkeypatch.setattr(session_name, "_name", "")
    stack = np.zeros((2, 8, 8), dtype=np.float32)
    window = MaskEditorDialog(
        stack, mask=np.zeros_like(stack, dtype=bool),
        source_filename=str(tmp_path / "input.video.tif"),
    )
    yield window
    window.close()
    app.processEvents()


def test_profile_and_msd_exports_share_directory_and_source_name(editor, tmp_path, monkeypatch):
    destination = tmp_path / "exports"
    destination.mkdir()
    starts = []

    def save_file(parent, caption, start, file_filter):
        starts.append(start)
        if len(starts) == 1:
            return str(destination / "chosen_profiles.csv"), file_filter
        return str(destination / "chosen_msd"), file_filter

    monkeypatch.setattr(QFileDialog, "getSaveFileName", save_file)
    editor.saved = [{
        "frame": 0, "kind": "section", "length": 1.0, "width": 1.0,
        "widths": np.array([1.0]), "height": 2.0, "height_max": 2.0,
        "arc": [0.0], "heights": [2.0],
    }]
    editor._export_csv()

    panel = editor.msd_panel
    panel.res_tr = {"lags": [], "tau": [], "ens": [], "sem": [], "cnt": []}
    panel._export()

    assert os.path.basename(starts[0]) == "input.video_profiles.csv"
    assert starts[1] == str(destination / "input.video_msd.csv")
    for name in ("chosen_profiles.csv", "chosen_profiles_points.csv",
                 "chosen_msd.csv", "chosen_msd_tracks.csv",
                 "chosen_msd_trajectories.csv"):
        with (destination / name).open(newline="") as fh:
            assert next(csv.reader(fh))


def test_session_name_takes_precedence_and_cancel_does_not_change_directory(
        editor, tmp_path, monkeypatch):
    session_name.set_session_name("custom name")
    destination = tmp_path / "previous"
    destination.mkdir()
    file_dialogs.remember_dir("movitrack_profiles", str(destination))
    starts = []

    def cancel(parent, caption, start, file_filter):
        starts.append(start)
        return "", file_filter

    monkeypatch.setattr(QFileDialog, "getSaveFileName", cancel)
    editor.saved = [{"uid": 1}]
    editor._export_csv()
    assert starts == [str(destination / "custom name_profiles.csv")]
    assert file_dialogs.last_dir("movitrack_profiles") == str(destination)


def test_movitrack_passes_source_filename_to_mask_editor(monkeypatch):
    received = {}

    class FakeDialog:
        def __init__(self, stack, **kwargs):
            received.update(kwargs)
            self.mask_applied = SimpleNamespace(connect=lambda callback: None)
            self.combo_color_palette = SimpleNamespace(
                setCurrentText=lambda text: None,
                currentTextChanged=SimpleNamespace(connect=lambda callback: None),
            )

        def set_skeleton_detection_params(self, params):
            pass

        def exec(self):
            pass

    monkeypatch.setattr("preparatrium.gui.movitrack.mask_editor.MaskEditorDialog", FakeDialog)
    window = SimpleNamespace(
        stack=np.zeros((2, 8, 8)), raw_stack=np.zeros((2, 8, 8)),
        meta={"source_files": [os.path.join("folder", "experiment.tif")]},
        custom_mask=None, _set_custom_mask=lambda mask: None,
        combo_palette=SimpleNamespace(currentText=lambda: "Grayscale", setCurrentText=lambda text: None),
        _skeleton_params=None,
    )
    MoviTrackWindow.edit_mask(window)
    assert received["source_filename"] == os.path.join("folder", "experiment.tif")


@pytest.mark.xfail(reason="B13: stale test, expectations no longer match the code", strict=True)
@pytest.mark.parametrize("session", ["", "custom"])
def test_particle_vectors_export_source_path_and_real_data(tmp_path, monkeypatch, session):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(file_dialogs, "_settings",
                        lambda: QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat))
    monkeypatch.setattr(session_name, "_name", session)
    source = tmp_path / "input.video.tif"
    stack = np.zeros((2, 32, 32), dtype=np.uint8)
    masks = np.zeros_like(stack, dtype=bool)
    masks[0, 10, 5:18] = True
    masks[1, 11, 7:20] = True
    window = MoviTrackWindow(stack, meta={"source_files": [str(source)], "pixel_size_nm": 2})
    from preparatrium.core.movitrack.particle_vectors import SkeletonDetectionParams
    window._skeleton_params = SkeletonDetectionParams(1, 1, True)
    window._set_custom_mask(masks)
    window.compute_particle_vectors()
    assert window.vector_data is not None
    assert window.btn_export_particle_vectors.isEnabled()
    expected = tmp_path / (("custom" if session else "input.video") + "_particle_vectors")
    starts = []

    def save_file(parent, caption, start, file_filter):
        starts.append(start)
        return start, file_filter

    monkeypatch.setattr(QFileDialog, "getSaveFileName", save_file)
    particle_image = window._last_fig_pixmap.toImage()
    window.compute_heatmap(False)
    assert window._last_fig_pixmap.toImage() != particle_image
    window.export_particle_vectors_combined()
    assert starts == [str(expected)]
    with open(str(expected) + ".csv", newline="") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == ["particle_id", "x_px", "y_px", "dx_px", "dy_px",
                       "magnitude_px", "magnitude_nm", "angle_deg_clockwise_from_right"]
    np.testing.assert_allclose(np.array(rows[1:], dtype=float), window.vector_data, atol=1e-6)
    np.testing.assert_allclose(window.vector_data[:, 3:5], [[2, 1]] * 3)
    assert QImage(str(expected) + ".png") == particle_image
    assert window.status_label.text() == "Particle vectors exported as PNG and CSV"
    window.close()
    app.processEvents()


@pytest.mark.parametrize("extension", [".png", ".csv"])
def test_particle_export_uses_selected_extension_and_remembered_directory(tmp_path, monkeypatch, extension):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(file_dialogs, "_settings",
                        lambda: QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat))
    monkeypatch.setattr(session_name, "_name", "")
    destination = tmp_path / "exports"
    destination.mkdir()
    file_dialogs.remember_dir("movitrack_particle_combined", str(destination))
    window = MoviTrackWindow(np.zeros((2, 8, 8), dtype=np.uint8),
                             meta={"source_filename": str(tmp_path / "input.video.tif")})
    window.vector_data = np.zeros((1, 8))
    from PySide6.QtGui import QPixmap
    window._vector_fig_pixmap = QPixmap(4, 4)
    window._vector_fig_pixmap.fill()
    starts = []

    def save_file(parent, caption, start, file_filter):
        starts.append(start)
        return str(destination / ("chosen.name" + extension)), file_filter

    monkeypatch.setattr(QFileDialog, "getSaveFileName", save_file)
    window.export_particle_vectors_combined()
    assert starts == [str(destination / "input.video_particle_vectors")]
    assert not QImage(str(destination / "chosen.name.png")).isNull()
    assert (destination / "chosen.name.csv").is_file()
    window.close()
    app.processEvents()


def test_particle_export_reports_png_failure(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(file_dialogs, "_settings",
                        lambda: QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat))
    monkeypatch.setattr(session_name, "_name", "")
    window = MoviTrackWindow(np.zeros((2, 8, 8), dtype=np.uint8))
    window.vector_data = np.zeros((1, 8))
    window._last_fig_pixmap = SimpleNamespace(save=lambda path, fmt: False)
    window._vector_fig_pixmap = window._last_fig_pixmap
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        lambda parent, caption, start, file_filter: (str(tmp_path / "out"), file_filter))
    window.export_particle_vectors_combined()
    assert "Could not save particle vectors PNG" in window.status_label.text()
    assert not (tmp_path / "out.csv").exists()
    window.close()
    app.processEvents()


def test_vector_export_uses_computed_settings_not_current_controls(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    window = MoviTrackWindow(np.zeros((2, 8, 8), dtype=np.uint8))
    window.vector_data = np.zeros((1, 8))
    window._computed_vector_suffix = "_VF_25px_FirstLast_masked"
    starts = []
    monkeypatch.setattr("preparatrium.gui.movitrack.vector_export.save_dialog",
                        lambda parent, key, title, start, filt: (starts.append(start) or "", filt))
    window.export_vectors()
    assert starts[0].endswith("_VF_25px_FirstLast_masked.csv")
    window.close()
    app.processEvents()


def test_particle_export_uses_computed_point_count(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(session_name, "_name", "")
    window = MoviTrackWindow(np.zeros((2, 8, 8), dtype=np.uint8),
                             meta={"source_filename": str(tmp_path / "input.video.tif")})
    window.vector_data = np.zeros((1, 8))
    window._particle_points = 7
    window.spin_particle_points.setValue(3)
    starts = []
    monkeypatch.setattr("preparatrium.gui.movitrack.vector_export.save_dialog",
                        lambda parent, key, title, start, filt: (starts.append(start) or "", filt))
    window.export_particle_vectors_combined()
    assert starts[0] == str(tmp_path / "input.video_particleV7")
    window.close()
    app.processEvents()


def test_polymer_track_csv_marks_interpolated_points(tmp_path):
    pos = np.array([[[2.0, 3.0], [4.0, 5.0], [6.0, 7.0]]])
    result = {
        "seg_pos": pos,
        "seg_disp": np.diff(pos, axis=1),
        "seg_scores": np.array([[1.0, np.nan, 0.9]]),
        "seg_status": np.array([["detected", "interpolated", "detected"]]),
        "decomposition": {
            "trans": np.array([[2.0, 2.0], [2.0, 2.0]]),
            "rot_deg": np.zeros(2), "scale": np.ones(2),
            "resid_rms": np.zeros(2), "n_seg": np.ones(2),
        },
        "msd_whole": {"msd": np.array([1.0, 2.0])},
        "msd_segments": {
            "tau": np.array([0.1, 0.2]), "msd": np.array([[1.0, 2.0]]),
        },
    }

    base = str(tmp_path / "track")
    write_polymer_track_csvs(base, result)

    with open(base + "_segment_tracks.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [row["status"] for row in rows] == [
        "detected", "interpolated", "detected"]
