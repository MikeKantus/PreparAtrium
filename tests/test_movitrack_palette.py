import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from core.video_annotations import COLOR_PALETTES
from gui.movitrack_mask_editor import MaskEditorDialog


@pytest.fixture
def editor():
    app = QApplication.instance() or QApplication([])
    stack = np.arange(128, dtype=np.float32).reshape(2, 8, 8)
    masks = np.zeros_like(stack, dtype=bool)
    masks[:, 2:6, 2:6] = True
    window = MaskEditorDialog(stack, mask=masks)
    yield window
    window.close()
    app.processEvents()


@pytest.mark.parametrize("name", list(COLOR_PALETTES))
def test_palette_matches_afm_loader_and_preserves_analysis(editor, name):
    initial_mask = editor.masks.copy()
    initial_stack = editor.height_stack.copy()
    params = editor._params()
    editor.ax.set_xlim(1, 5)
    editor.ax.set_ylim(6, 2)

    editor.combo_color_palette.setCurrentText(name)
    cmap = editor._frame_im.get_cmap()
    ramp = np.arange(256, dtype=np.uint8).reshape(-1, 1)
    palette = COLOR_PALETTES[name]
    bgr = cv2.cvtColor(ramp, cv2.COLOR_GRAY2BGR) if palette is None else cv2.applyColorMap(ramp, palette)
    expected_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).reshape(256, 3)
    np.testing.assert_array_equal(np.rint(cmap(np.arange(256))[:, :3] * 255).astype(np.uint8),
                                  expected_rgb)
    np.testing.assert_array_equal(editor.masks, initial_mask)
    np.testing.assert_array_equal(editor.height_stack, initial_stack)
    assert editor._params() == params
    assert editor.ax.get_xlim() == (1, 5)
    assert editor.ax.get_ylim() == (6, 2)
    assert editor._masked_im.get_cmap() is cmap
    assert cmap(np.ma.masked) == (0.0, 0.0, 0.0, 1.0)
    assert np.ma.getmaskarray(editor._masked_im.get_array())[0, 0]

    editor.slider.setValue(1)
    assert editor.combo_color_palette.currentText() == name
    np.testing.assert_array_equal(editor._frame_im.get_cmap().colors, cmap.colors)
    assert np.ma.getmaskarray(editor._masked_im.get_array())[0, 0]

    editor.mode = "paint"
    editor.sp_brush.setValue(1)
    editor._paint(0, 0)
    assert not np.ma.getmaskarray(editor._masked_im.get_array())[0, 0]
