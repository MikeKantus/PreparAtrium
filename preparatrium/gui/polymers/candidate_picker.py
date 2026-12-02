"""Clickable frame label and the dialog that asks the user to pick the right candidate when tracking is uncertain.

Moved from preparatrium/gui/polymers/polymer_tracker_dialog.py during the reorganization (code unchanged).
"""
import numpy as np
import cv2
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QDialog, QLabel, QPushButton, QVBoxLayout


class _ClickLabel(QLabel):
    clicked = Signal(int, int, int)  # y, x, button (1=left, 2=right)

    def __init__(self, pixmap_size_getter, parent=None):
        super().__init__(parent)
        self._pixmap_size_getter = pixmap_size_getter
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(200, 200)

    def mousePressEvent(self, ev):
        pix = self.pixmap()
        if pix is None:
            return
        pw, ph = pix.width(), pix.height()
        ox = (self.width() - pw) / 2.0
        oy = (self.height() - ph) / 2.0
        x = (ev.position().x() - ox) * self._pixmap_size_getter()[1] / pw
        y = (ev.position().y() - oy) * self._pixmap_size_getter()[0] / ph
        if 0 <= x < self._pixmap_size_getter()[1] and 0 <= y < self._pixmap_size_getter()[0]:
            button = 1 if ev.button() == Qt.LeftButton else 2 if ev.button() == Qt.RightButton else 0
            self.clicked.emit(int(round(y)), int(round(x)), button)


class _CandidatePickerDialog(QDialog):
    """Modal prompt shown when tracking is uncertain: the frame is displayed with the
    candidate positions as numbered red circles (yellow cross = last known position);
    the user clicks the candidate that is the tracked polymer, or skips the frame."""

    def __init__(self, frame_u8, mask, candidates, last_pos=None, title="", parent=None):
        super().__init__(parent)
        self.setWindowTitle(title or "Confirm tracked polymer")
        self.choice = None
        self.candidates = list(candidates)
        self._frame_u8 = frame_u8
        self._mask = mask
        self._last_pos = last_pos
        self._frame_shape = frame_u8.shape
        H, W = frame_u8.shape
        rgb = cv2.cvtColor(np.ascontiguousarray(frame_u8), cv2.COLOR_GRAY2RGB)
        if mask is not None and mask.any():
            rgb[mask] = (rgb[mask].astype(np.float32) * 0.35 + np.array([0, 220, 0]) * 0.65).astype(np.uint8)
        for i, c in enumerate(self.candidates):
            y, x = int(round(c["pos"][0])), int(round(c["pos"][1]))
        self.label = _ClickLabel(lambda: (H, W))
        self.label.clicked.connect(self._on_click)
        btn_skip = QPushButton("Skip (treat as missing)")
        btn_skip.clicked.connect(self._on_skip)
        btn_cancel = QPushButton("Cancel (abort tracking)")
        btn_cancel.clicked.connect(self.reject)
        
        # Store original candidates for right-click addition
        self._original_candidates = list(candidates)
        
        # Initial render
        self._update_image()
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Click the numbered candidate that is the tracked polymer. "
                             "Yellow cross = last position. Right-click to add a new candidate."))
        lay.addWidget(self.label)
        lay.addWidget(btn_skip)
        lay.addWidget(btn_cancel)

    def _on_click(self, y, x, button):
        if button == 2:  # Right-click
            # Add a new candidate at the clicked position
            new_candidate = {"pos": np.array([float(y), float(x)])}
            self.candidates.append(new_candidate)
            self.choice = len(self.candidates) - 1
            self._update_image()
            return
        
        if not self.candidates:
            return
        dists = [float(np.hypot(c["pos"][0] - y, c["pos"][1] - x)) for c in self.candidates]
        j = int(np.argmin(dists))
        if dists[j] <= 25:
            self.choice = j
            self.accept()

    def _on_skip(self):
        self.choice = None
        self.accept()
    
    def _update_image(self):
        """Regenerate the image with current candidates."""
        H, W = self._frame_shape
        rgb = cv2.cvtColor(np.ascontiguousarray(self._frame_u8), cv2.COLOR_GRAY2RGB)
        if self._mask is not None and self._mask.any():
            rgb[self._mask] = (rgb[self._mask].astype(np.float32) * 0.35 + np.array([0, 220, 0]) * 0.65).astype(np.uint8)
        for i, c in enumerate(self.candidates):
            y, x = int(round(c["pos"][0])), int(round(c["pos"][1]))
            cv2.circle(rgb, (x, y), 8, (255, 80, 80), 2)
            cv2.putText(rgb, str(i), (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        if self._last_pos is not None and np.isfinite(self._last_pos).all():
            ly, lx = int(round(self._last_pos[0])), int(round(self._last_pos[1]))
            cv2.drawMarker(rgb, (lx, ly), (0, 255, 255), cv2.MARKER_CROSS, 12, 2)
        qimg = QImage(rgb.data, W, H, 3 * W, QImage.Format_RGB888).copy()
        self.label.setPixmap(QPixmap.fromImage(qimg))
