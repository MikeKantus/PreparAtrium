import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from preparatrium.gui.loader.loader_panel import AFMLoaderWidget


@pytest.fixture
def loader(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(AFMLoaderWidget, "_load_settings", lambda self: None)
    widget = AFMLoaderWidget()
    stack = np.arange(128, dtype=np.float32).reshape(2, 8, 8)
    widget.original_stack = stack.copy()
    widget.current_stack = stack.copy()
    widget.meta["processing_history"] = []
    yield widget
    widget.close()
    app.processEvents()


def history(loader):
    return [loader.list_history.item(i).text() for i in range(loader.list_history.count())]


def test_replaced_preview_is_not_recorded_and_accept_is_not_duplicated(loader, monkeypatch):
    monkeypatch.setattr("preparatrium.core.processing.basic_filters.remove_plane", lambda frame: frame + 100)
    monkeypatch.setattr("preparatrium.core.processing.basic_filters.polynomial_flatten", lambda frame, order: frame + 10)
    initial = loader.current_stack.copy()
    loader.combo_level.setCurrentText("Plane")
    loader.apply_filters()
    np.testing.assert_array_equal(loader.processed_stack, initial + 100)
    assert history(loader) == loader.meta["processing_history"] == []

    loader.combo_level.setCurrentText("None")
    loader.combo_flatten.setCurrentText("Polynomial")
    loader.apply_filters()
    np.testing.assert_array_equal(loader.processed_stack, initial + 10)
    assert history(loader) == loader.meta["processing_history"] == []
    loader.accept_preview()
    np.testing.assert_array_equal(loader.current_stack, initial + 10)
    assert history(loader) == loader.meta["processing_history"] == [
        "Basic filters applied: level=None, flatten=Polynomial"]
    loader.accept_preview()
    assert len(history(loader)) == 1


def test_accepted_operations_are_retained_and_unaccepted_advanced_replaced(loader, monkeypatch):
    monkeypatch.setattr("preparatrium.core.processing.basic_filters.remove_plane", lambda frame: frame + 2)
    monkeypatch.setattr("preparatrium.core.processing.advanced_pipeline.plane_fit_subtract", lambda frame, **kwargs: frame + 100)
    loader.combo_level.setCurrentText("Plane")
    loader.apply_filters()
    loader.accept_preview()
    accepted = loader.current_stack.copy()
    loader.chk_plane_level.setChecked(True)
    loader.apply_advanced_pipeline(loader.current_stack)
    assert len(history(loader)) == 1
    loader._masked_stack_op(lambda frame, mask: frame + 5, "Advanced flatten")
    np.testing.assert_array_equal(loader.processed_stack, accepted + 5)
    loader.accept_preview()
    assert history(loader) == loader.meta["processing_history"]
    assert len(history(loader)) == 2
    assert history(loader)[1] == "Advanced flatten applied"


def test_histogram_and_templates_replace_pending_and_clear_history(loader):
    loader._apply_template([("histogram", {"low": 10, "high": 90})])
    assert not history(loader)
    loader.slider_lower.setValue(20)
    loader.accept_preview()
    assert history(loader) == loader.meta["processing_history"] == ["Histogram clipping: 20% - 100%"]
    loader._apply_template([("histogram", {"low": 10, "high": 90})])
    loader.accept_preview()
    assert history(loader)[1] == "Template 'unnamed' applied"
    loader.btn_delete_history.click()
    assert history(loader) == loader.meta["processing_history"] == []


def test_remove_lines_undo_and_reset_discard_pending_history(loader, monkeypatch):
    monkeypatch.setattr("preparatrium.core.processing.remove_lines.remove_lines", lambda frame, y0, y1: frame + 1)
    loader._line_points = [1, 2]
    loader._apply_remove_lines()
    loader._line_points = [3, 4]
    loader._apply_remove_lines()
    loader._undo_remove_lines()
    loader.accept_preview()
    assert history(loader) == loader.meta["processing_history"] == ["Remove lines 1-2 (frame 0)"]
    loader._line_points = [2, 3]
    loader._apply_remove_lines()
    loader.restart_editing()
    assert history(loader) == loader.meta["processing_history"] == []
    loader.accept_preview()
    assert history(loader) == []


def test_advanced_preview_acceptance_and_stale_line_undo(loader, monkeypatch):
    monkeypatch.setattr("preparatrium.core.processing.remove_lines.remove_lines", lambda frame, y0, y1: frame + 1)
    loader._line_points = [1, 2]
    loader._apply_remove_lines()
    loader.apply_advanced_pipeline(loader.current_stack)
    preview = loader.processed_stack.copy()
    loader._undo_remove_lines()
    np.testing.assert_array_equal(loader.processed_stack, preview)
    assert loader.status_label.text().replace("\u200b", "") == "Nothing to undo."
    loader.accept_preview()
    assert len(history(loader)) == 1
    assert history(loader) == loader.meta["processing_history"]
    assert history(loader)[0].startswith("Advanced filters:")
