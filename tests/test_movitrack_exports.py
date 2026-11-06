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
from PySide6.QtWidgets import QApplication, QFileDialog

from core import session_name
from gui.movitrack_mask_editor import MaskEditorDialog
from gui.movitrack_window import MoviTrackWindow


@pytest.fixture
def editor(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(
        session_name, "_settings",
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
    session_name.remember_dir("movitrack_profiles", str(destination))
    starts = []

    def cancel(parent, caption, start, file_filter):
        starts.append(start)
        return "", file_filter

    monkeypatch.setattr(QFileDialog, "getSaveFileName", cancel)
    editor.saved = [{"uid": 1}]
    editor._export_csv()
    assert starts == [str(destination / "custom name_profiles.csv")]
    assert session_name.last_dir("movitrack_profiles") == str(destination)


def test_movitrack_passes_source_filename_to_mask_editor(monkeypatch):
    received = {}

    class FakeDialog:
        def __init__(self, stack, **kwargs):
            received.update(kwargs)
            self.mask_applied = SimpleNamespace(connect=lambda callback: None)

        def exec(self):
            pass

    monkeypatch.setattr("gui.movitrack_mask_editor.MaskEditorDialog", FakeDialog)
    window = SimpleNamespace(
        stack=np.zeros((2, 8, 8)), raw_stack=np.zeros((2, 8, 8)),
        meta={"source_files": [os.path.join("folder", "experiment.tif")]},
        custom_mask=None, _set_custom_mask=lambda mask: None,
    )
    MoviTrackWindow.edit_mask(window)
    assert received["source_filename"] == os.path.join("folder", "experiment.tif")
