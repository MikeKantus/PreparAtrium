"""GUI smoke test (QT_QPA_PLATFORM=offscreen): Miguel's workflow end to end.

main window -> loader (open folder, load frames, filters, accept)
            -> drift -> kymograph / MoviTrack ; Analyticum window.
Only checks that windows open and pass data along; values are covered by
test_baseline.py.
"""
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import Qt, QItemSelectionModel
from PySide6.QtWidgets import QListWidgetItem

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning",
                                        "ignore::PendingDeprecationWarning")


def _item(folder):
    item = QListWidgetItem(Path(folder).name)
    item.setData(Qt.UserRole, str(folder))
    return item


def _load(loader, folder, n=10):
    loader.preview_folder_contents(_item(folder))
    lst = loader.list_files
    lst.blockSignals(True)
    for i in range(min(n, lst.count())):
        lst.item(i).setSelected(True)
    lst.selectionModel().setCurrentIndex(lst.indexFromItem(lst.item(0)), QItemSelectionModel.NoUpdate)
    lst.blockSignals(False)
    loader.on_list_selection_changed()


@pytest.fixture
def main_window(qapp):
    from preparatrium.gui.main_window import MainWindow
    from preparatrium.gui.styles.app_theme import apply_theme
    apply_theme(qapp)
    win = MainWindow()
    win.show()
    qapp.processEvents()
    yield win
    win.close()
    qapp.processEvents()


def test_app_starts(main_window):
    assert main_window.loader is not None
    assert main_window.windowTitle()


@pytest.mark.parametrize("name", ["jpk_series", "qi", "asd"])
def test_open_each_example_folder(main_window, data, name):
    loader = main_window.loader
    _load(loader, data(name, "cached"))
    assert loader.current_stack is not None and loader.current_stack.ndim == 3


def test_full_workflow(main_window, data, qapp):
    loader = main_window.loader
    _load(loader, data("asd", "cached"), n=15)

    loader.combo_level.setCurrentText("Plane")
    loader.apply_filters()
    loader.accept_preview()
    assert loader.list_history.count() == 1

    loader.send_to_drift()
    qapp.processEvents()
    drift = main_window.drift_widget
    assert drift is not None and drift.isVisible()
    drift.align_template_matching()
    drift.accept_preview()

    drift.open_kymo_panel()
    qapp.processEvents()
    assert drift.kymo_window.isVisible()

    drift.open_movitrack()
    qapp.processEvents()
    assert drift.movitrack_window.isVisible()

    loader.open_movitrack()
    qapp.processEvents()
    assert loader.movitrack_window.isVisible()

    main_window.close_drift_panel()
    qapp.processEvents()
    assert loader.isVisible()


def test_movitrack_subdialogs_open(qapp, data):
    from preparatrium.gui.movitrack.mask_editor import MaskEditorDialog
    from preparatrium.gui.movitrack.movitrack_window import MoviTrackWindow
    stack = np.random.default_rng(0).random((5, 40, 40)).astype(np.float32)
    win = MoviTrackWindow(stack=stack, meta={})
    win.show()
    dlg = MaskEditorDialog(stack, px_x_nm=1, px_y_nm=1, dt_s=1)
    dlg.show()
    qapp.processEvents()
    assert dlg.msd_panel is not None


@pytest.mark.xfail(reason="B09: main-window kymograph panel crashes without a stack", strict=True)
def test_main_window_kymo_without_stack(main_window):
    main_window.open_kymo_panel()
    assert main_window.video_label.text() == "Load and send an AFM stack first"


@pytest.mark.xfail(reason="B09: main-window kymograph panel is never added to the layout", strict=True)
def test_main_window_kymo_with_stack(main_window, data, qapp):
    loader = main_window.loader
    _load(loader, data("asd", "cached"), n=5)
    main_window.load_afm(loader.current_stack, loader.meta)
    main_window.open_kymo_panel()
    qapp.processEvents()
    assert main_window.kymo_panel.parent() is not None


def test_analyticum_window_starts(qapp, data):
    from preparatrium.gui.analyticum.analyticum_window import AnalyticumWindow
    win = AnalyticumWindow()
    win.show()
    qapp.processEvents()
    assert win.isVisible()
