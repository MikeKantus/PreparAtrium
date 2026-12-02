"""Mask editor frame navigation, playback, mouse mode and brightness / contrast.

Part of MaskEditorDialog: methods split from gui/movitrack_mask_editor.py during the reorganization (code unchanged).
"""
from PySide6.QtWidgets import QButtonGroup, QGroupBox, QPushButton, QVBoxLayout
from preparatrium.core.processing.segmentation import apply_brightness_contrast


class EditorFramesMixin:
    """Mask editor frame navigation, playback, mouse mode and brightness / contrast."""

    def _set_frame(self, value):
        self.frame = int(value)
        self.frame_label.setText(f"Frame {self.frame} / {self.n_frames - 1}")
        self._pending = []
        self._redraw()
        self._update_hist()

    def _toggle_play(self, on):
        self.btn_play.setText("Pause" if on else "Play")
        self._timer.start() if on else self._timer.stop()

    def _next_frame(self):
        self.slider.setValue((self.frame + 1) % self.n_frames)

    def _set_mode(self, mode):
        self.mode = mode
        self._pending = []
        self._redraw()

    def _reset_bc(self):
        for s, v in ((self.sl_bright, 0), (self.sl_contrast, 100), (self.sl_upper, 1000)):
            s.blockSignals(True)
            s.setValue(v)
            s.blockSignals(False)
        self._on_param_changed()

    def _display_img(self):
        """Current frame with the brightness/contrast gain used for segmentation."""
        p = self._params()
        lo, hi = self._vrange
        return apply_brightness_contrast(self.height_img, p["brightness"], p["contrast"], lo, hi)

    def _build_mode_box(self):
        modes = QGroupBox("Mouse mode")
        mv = QVBoxLayout(modes)
        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        for key, text in [
            ("navigate", "Navigate (zoom/pan)"),
            ("path", "Trace polymer path (left: add, right/double: finish)"),
            ("section", "Cross-section line (2 clicks)"),
            ("paint", "Paint mask"),
            ("erase", "Erase mask"),
        ]:
            b = QPushButton(text)
            b.setCheckable(True)
            b.setChecked(key == "navigate")
            b.clicked.connect(lambda _=False, k=key: self._set_mode(k))
            self.mode_group.addButton(b)
            mv.addWidget(b)
        return modes
