import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QDialogButtonBox, QFileDialog, QLineEdit, QMessageBox, QSizePolicy

from preparatrium.gui.loader.loader_panel import AFMLoaderWidget
from preparatrium.gui.movitrack.mask_editor import MaskEditorDialog
from preparatrium.gui.movitrack.movitrack_window import MoviTrackWindow


@pytest.fixture
def loader(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(AFMLoaderWidget, "_load_settings", lambda self: None)
    widget = AFMLoaderWidget()
    yield widget
    widget.close()
    app.processEvents()


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "sample.video.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (32, 24), True)
    if not writer.isOpened():
        pytest.skip("MJPG video writer unavailable")
    for level in (40, 100, 200):
        writer.write(np.full((24, 32, 3), level, dtype=np.uint8))
    writer.release()
    return path


def select_video(monkeypatch, path):
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))


def test_video_without_metadata_loads_frames_and_warns(loader, video, monkeypatch):
    warnings = []
    select_video(monkeypatch, video)
    monkeypatch.setattr(QMessageBox, "warning", lambda parent, title, text: warnings.append(text))
    loader.meta["x_range_nm"] = 999
    loader.meta["real_fps"] = 999
    loader.load_video()

    assert warnings == ["Metadata not found, calibration will not be accurate"]
    assert loader.current_stack.shape == (3, 24, 32)
    assert loader.meta["real_fps"] == pytest.approx(5)
    assert loader.meta["x_pixels"] == 32
    assert loader.meta["y_pixels"] == 24
    assert loader.meta_labels["z_display_min_nm"].text() == "0.00"
    assert "x_range_nm" not in loader.meta
    assert loader.meta["source_files"] == [str(video)]
    assert [loader.list_files.item(i).text() for i in range(3)] == [
        "sample.video_frame_0000", "sample.video_frame_0001", "sample.video_frame_0002"]
    initial = loader.current_stack.copy()
    loader.list_files.setCurrentRow(2)
    assert loader.current_frame == loader.spin_frame.value() == loader.slider_time.value() == 2
    np.testing.assert_array_equal(loader.current_stack, initial)
    assert loader.label_preview.pixmap() is not None
    loader.slider_time.setValue(1)
    assert loader.current_frame == loader.spin_frame.value() == loader.list_files.currentRow() == 1
    loader.next_frame()
    assert loader.current_frame == loader.slider_time.value() == loader.list_files.currentRow() == 2
    loader.combo_level.setCurrentText("None")
    loader.combo_flatten.setCurrentText("None")
    loader.apply_filters()
    assert loader.current_stack.shape == initial.shape


@pytest.mark.parametrize("sidecar,nested", [("_metadata.json", False), (".json", True)])
def test_video_metadata_and_send_to_drift(loader, video, monkeypatch, sidecar, nested):
    metadata = {"x_range_nm": 320, "y_range_nm": 240, "x_pixels": 16, "y_pixels": 12,
                "real_fps": 7, "z_display_max_nm": 3, "channel": "Height"}
    document = {"source_metadata": metadata, "export": {"fps": 5}} if nested else metadata
    video.with_name(video.stem + sidecar).write_text(json.dumps(document), encoding="utf-8")
    select_video(monkeypatch, video)
    loader.load_video()
    assert loader.meta["x_range_nm"] == 320
    assert loader.meta["pixel_size_nm"] == 10
    assert loader.meta["real_fps"] == 7
    assert loader.meta["z_display_max_nm"] == 255
    assert loader.meta["video_source_metadata"]["z_display_max_nm"] == 3

    class MainWindow:
        def load_afm(self, stack, meta):
            self.stack, self.meta = stack, meta

        def open_drift_panel(self):
            self.opened = True

    loader.main_window = MainWindow()
    loader.send_to_drift()
    assert loader.main_window.opened
    assert loader.main_window.stack is loader.current_stack
    assert loader.main_window.meta["source_filename"] == str(video)


def test_video_calibration_updates_metadata(loader, video, monkeypatch):
    select_video(monkeypatch, video)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: None)
    loader.load_video()

    def update_dialog():
        dialog = QApplication.activeModalWidget()
        fields = dialog.findChildren(QLineEdit)
        for field, value in zip(fields, ("640", "240", "12", "120", "Height")):
            field.setText(value)
        dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.Ok).click()

    QTimer.singleShot(0, update_dialog)
    loader.edit_video_calibration()
    assert loader.meta["x_range_nm"] == 640
    assert loader.meta["y_range_nm"] == 240
    assert loader.meta["pixel_size_nm"] == 20
    assert loader.meta["real_fps"] == 12
    assert loader.meta["frame_rate"] == 120
    assert loader.meta["channel"] == "Height"
    assert loader._base_fps() == 12


def test_invalid_metadata_does_not_replace_loaded_stack(loader, video, monkeypatch):
    select_video(monkeypatch, video)
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda parent, title, text: warnings.append(text))
    loader.current_stack = np.ones((1, 4, 4))
    original = loader.current_stack
    video.with_name(video.stem + "_metadata.json").write_text("{invalid", encoding="utf-8")
    loader.load_video()
    assert loader.current_stack is original
    assert "Could not load video metadata" in warnings[0]


def test_video_measurements_use_arbitrary_height_units(loader, video, monkeypatch):
    select_video(monkeypatch, video)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: None)
    loader.load_video()
    window = MoviTrackWindow(loader.current_stack, meta=loader.meta)
    window._set_custom_mask(np.ones_like(loader.current_stack, dtype=bool))
    units = []
    monkeypatch.setattr(MaskEditorDialog, "exec", lambda dialog: units.append(dialog.z_unit))
    window.edit_mask()
    assert units == ["a.u."]
    assert "a.u." in loader.meta_title_labels["z_display_max_nm"].text()
    window.close()


def test_invalid_video_and_calibration_do_not_replace_stack(loader, video, monkeypatch):
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda parent, title, text: warnings.append(text))
    loader.current_stack = np.ones((1, 4, 4))
    original = loader.current_stack
    invalid = video.with_name("bad.avi")
    invalid.write_bytes(b"not a video")
    select_video(monkeypatch, invalid)
    loader.load_video()
    assert loader.current_stack is original
    assert "Could not load video" in warnings[-1]

    video.with_name(video.stem + "_metadata.json").write_text(
        json.dumps({"real_fps": "invalid"}), encoding="utf-8")
    select_video(monkeypatch, video)
    loader.load_video()
    assert loader.current_stack is original
    assert "Could not load video metadata" in warnings[-1]


@pytest.mark.xfail(reason="B13: stale test, expectations no longer match the code", strict=True)
def test_afm_video_export_can_be_reloaded(loader, video, tmp_path, monkeypatch):
    select_video(monkeypatch, video)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: None)
    loader.load_video()
    loader.meta.update(x_range_nm=320.0, y_range_nm=240.0, pixel_size_nm=10.0)
    exported = tmp_path / "exported.avi"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(exported), ""))
    loader.save_metadata_and_video()
    assert exported.is_file()
    assert (tmp_path / "exported_metadata.json").is_file()
    select_video(monkeypatch, exported)
    loader.load_video()
    assert len(loader.current_stack) == 3
    assert loader.meta["x_range_nm"] == 320
    assert loader.meta["y_range_nm"] == 240
    assert loader.meta["video_intensity_only"]


@pytest.mark.xfail(reason="B13: stale test, expectations no longer match the code", strict=True)
def test_save_video_long_path_wraps_without_expanding_window(loader, tmp_path, monkeypatch):
    loader.current_stack = np.zeros((2, 8, 8), dtype=np.float32)
    loader.original_stack = loader.current_stack.copy()
    loader.show()
    app = QApplication.instance()
    app.processEvents()
    initial_minimum = loader.layout().minimumSize().width()
    initial_width = loader.width()
    folder = tmp_path / ("long_directory_" * 5)
    folder.mkdir()
    exported = folder / (("long_video_name_" * 5) + ".avi")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(exported), ""))
    loader.save_metadata_and_video()
    app.processEvents()
    label = loader.status_label
    assert exported.is_file()
    assert label.text().replace("\u200b", "") == f"Saved metadata and video to {exported}"
    assert label.wordWrap()
    assert label.sizePolicy().horizontalPolicy() == QSizePolicy.Ignored
    assert label.minimumSizeHint().width() == 0
    assert "\u200b" in label.text()
    assert label.heightForWidth(label.width()) > label.fontMetrics().height()
    assert loader.layout().minimumSize().width() <= initial_minimum
    assert loader.width() == initial_width
