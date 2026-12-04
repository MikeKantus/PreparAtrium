import os
import sys
from types import ModuleType

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import tifffile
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


@pytest.mark.parametrize("kind", ["ML background", "ML mask leveling"])
def test_ml_flatten_uses_cpu_and_preserves_pending_history(loader, monkeypatch, kind):
    module = ModuleType("afmlevel.background_model" if kind == "ML background" else "afmlevel.mask_model")
    calls = []

    def level(stack, **kwargs):
        calls.append(kwargs)
        return stack + 3

    module.level_ml_bg = level
    module.level_ml_mask = level
    monkeypatch.setitem(sys.modules, "afmlevel", ModuleType("afmlevel"))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    loader.current_stack = np.ones((2, 128, 128), dtype=np.float32)
    loader.processed_stack = loader.current_stack + 2
    loader._pending_history = ["Previous operation"]
    loader.combo_ml_flatten.setCurrentText(kind)
    loader._apply_ml_flatten()
    np.testing.assert_array_equal(loader.processed_stack, loader.current_stack + 5)
    assert calls[0]["device"] == "cpu"
    assert loader._pending_history[0] == "Previous operation"
    loader.accept_preview()
    assert history(loader) == loader.meta["processing_history"]
    assert len(history(loader)) == 2


def test_ml_failure_preserves_preview(loader, monkeypatch):
    module = ModuleType("afmlevel.background_model")

    def fail(stack, **kwargs):
        stack[:] = 0
        raise ValueError("model unavailable")

    module.level_ml_bg = fail
    monkeypatch.setitem(sys.modules, "afmlevel", ModuleType("afmlevel"))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    loader.current_stack = np.ones((2, 128, 128), dtype=np.float32)
    loader.processed_stack = loader.current_stack + 2
    loader._pending_history = ["Previous operation"]
    loader._apply_ml_flatten()
    np.testing.assert_array_equal(loader.processed_stack, loader.current_stack + 2)
    assert loader._pending_history == ["Previous operation"]
    assert "model unavailable" in loader.status_label.text()


def test_ml_background_rejects_small_image_without_changing_preview(loader):
    loader.processed_stack = loader.current_stack + 2
    loader._pending_history = ["Previous operation"]
    loader._apply_ml_flatten()
    np.testing.assert_array_equal(loader.processed_stack, loader.current_stack + 2)
    assert loader._pending_history == ["Previous operation"]
    assert "128 x 128" in loader.status_label.text()


def test_ml_mask_preserves_single_frame_stack_dimension(loader, monkeypatch):
    module = ModuleType("afmlevel.mask_model")
    module.level_ml_mask = lambda stack, **kwargs: stack[0] + 1
    monkeypatch.setitem(sys.modules, "afmlevel", ModuleType("afmlevel"))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    loader.current_stack = np.ones((1, 8, 8), dtype=np.float32)
    loader.combo_ml_flatten.setCurrentText("ML mask leveling")
    loader._apply_ml_flatten()
    np.testing.assert_array_equal(loader.processed_stack, loader.current_stack + 1)


def test_gpu_selection_reports_unavailability_and_does_not_process(loader, monkeypatch):
    module = ModuleType("afmlevel.background_model")
    calls = []
    module.level_ml_bg = lambda stack, **kwargs: calls.append(kwargs)
    monkeypatch.setitem(sys.modules, "afmlevel", ModuleType("afmlevel"))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    loader.processed_stack = loader.current_stack + 2
    loader._pending_history = ["Previous operation"]
    loader.combo_ml_device.setCurrentText("GPU")
    assert "GPU is temporarily unavailable" in loader.status_label.text()
    loader._apply_ml_flatten()
    assert "GPU is temporarily unavailable" in loader.status_label.text()
    assert not calls
    np.testing.assert_array_equal(loader.processed_stack, loader.current_stack + 2)
    assert loader._pending_history == ["Previous operation"]
    loader.combo_ml_device.setCurrentText("CPU")
    assert "CPU" in loader.status_label.text()


def test_ml_mask_preview_edit_export_and_stale_source(loader, monkeypatch, tmp_path):
    module = ModuleType("afmlevel.mask_model")

    def mask_model(stack, **kwargs):
        assert kwargs["device"] == "cpu"
        result = np.ones(stack.shape, dtype=np.uint8)
        result[:, 3:5, 3:5] = 0
        return result

    module.ml_mask = mask_model
    module.ml_edges = mask_model
    monkeypatch.setitem(sys.modules, "afmlevel", ModuleType("afmlevel"))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    original = loader.current_stack.copy()
    loader._generate_ml_mask()
    np.testing.assert_array_equal(loader.current_stack, original)
    assert loader.processed_stack is None
    assert loader.chk_show_ml_mask.isChecked()
    assert loader._active_ml_mask().sum() == 8
    loader._edit_ml_mask("dilate")
    assert loader._active_ml_mask().sum() > 8
    output = tmp_path / "mask.tif"
    monkeypatch.setattr("preparatrium.gui.loader.advanced_tools.save_dialog",
                        lambda *args: (str(output), ""))
    loader._export_ml_mask()
    np.testing.assert_array_equal(tifffile.imread(output), loader._active_ml_mask().astype(np.uint8))
    loader.processed_stack = loader.current_stack + 1
    assert loader._active_ml_mask() is None
    loader._export_ml_mask()
    assert "current preview" in loader.status_label.text()
