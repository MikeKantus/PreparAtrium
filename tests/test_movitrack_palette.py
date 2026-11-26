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

from preparatrium.core.annotations import COLOR_PALETTES
from preparatrium.gui.movitrack.mask_editor import MaskEditorDialog
from preparatrium.gui.movitrack.movitrack_window import MoviTrackWindow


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


@pytest.mark.parametrize("name", list(COLOR_PALETTES))
def test_movitrack_video_palette_is_visual_only(name):
    app = QApplication.instance() or QApplication([])
    stack = np.stack([np.full((8, 8), 64, dtype=np.uint8),
                      np.full((8, 8), 192, dtype=np.uint8)])
    masks = np.zeros_like(stack, dtype=bool)
    masks[:, :4, :4] = True
    window = MoviTrackWindow(stack)
    window._set_custom_mask(masks)
    initial_stack = window.stack.copy()
    initial_raw = window.raw_stack.copy()
    window.combo_palette.setCurrentText(name)

    for frame, value in enumerate((64, 192)):
        window.video_slider.setValue(frame)
        pixel = np.full((1, 1), value, dtype=np.uint8)
        palette = COLOR_PALETTES[name]
        bgr = cv2.cvtColor(pixel, cv2.COLOR_GRAY2BGR) if palette is None else cv2.applyColorMap(pixel, palette)
        expected = tuple(int(c) for c in bgr[0, 0, ::-1])
        image = window.video_label.pixmap().toImage()
        masked = window.masked_label.pixmap().toImage()
        assert image.pixelColor(image.width() // 4, image.height() // 4).getRgb()[:3] == expected
        assert masked.pixelColor(masked.width() // 4, masked.height() // 4).getRgb()[:3] == expected
        assert masked.pixelColor(3 * masked.width() // 4, 3 * masked.height() // 4).getRgb()[:3] == (0, 0, 0)

    np.testing.assert_array_equal(window.stack, initial_stack)
    np.testing.assert_array_equal(window.raw_stack, initial_raw)
    np.testing.assert_array_equal(window.custom_mask, masks)
    window.close()
    app.processEvents()


def test_palette_follows_between_movitrack_and_mask_editor(monkeypatch):
    app = QApplication.instance() or QApplication([])
    stack = np.arange(128, dtype=np.uint8).reshape(2, 8, 8)
    window = MoviTrackWindow(stack)
    window._set_custom_mask(np.ones_like(stack, dtype=bool))
    window.combo_palette.setCurrentText("Viridis")
    seen = []

    def fake_exec(dialog):
        seen.append(dialog.combo_color_palette.currentText())
        if len(seen) == 1:
            dialog.combo_color_palette.setCurrentText("Plasma")
            assert window.combo_palette.currentText() == "Plasma"
        return 0

    monkeypatch.setattr(MaskEditorDialog, "exec", fake_exec)
    window.edit_mask()
    window.edit_mask()
    assert seen == ["Viridis", "Plasma"]
    window.close()
    app.processEvents()
