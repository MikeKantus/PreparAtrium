"""Dialog to draw a rectangular region of interest on a frame.

Moved from preparatrium/gui/movitrack/mask_editor.py during the reorganization (code unchanged).
"""
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.widgets import RectangleSelector
from PySide6.QtWidgets import QDialog, QPushButton, QVBoxLayout
from preparatrium.core.movitrack.frames import display_range


class RoiPickerDialog(QDialog):
    """Drag a rectangle over the image; result is (x0, y0, x1, y1) in pixels."""

    def __init__(self, image, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Select region for the vector grid")
        self.resize(700, 700)
        self.roi = None
        self._pending = None

        fig = Figure(figsize=(6, 6))
        self.canvas = FigureCanvasQTAgg(fig)
        ax = fig.add_subplot(111)
        lo, hi = display_range(image)
        ax.imshow(image, cmap="gray", vmin=lo, vmax=hi)
        self._selector = RectangleSelector(ax, self._on_select, useblit=False, interactive=True, button=[1])

        ok = QPushButton("Use region")
        ok.clicked.connect(self._accept)
        layout = QVBoxLayout(self)
        layout.addWidget(self.canvas)
        layout.addWidget(ok)

    def _on_select(self, press, release):
        self._pending = (press.xdata, press.ydata, release.xdata, release.ydata)

    def _accept(self):
        if self._pending is None or None in self._pending:
            return
        x0, y0, x1, y1 = self._pending
        self.roi = (int(min(x0, x1)), int(min(y0, y1)), int(max(x0, x1)), int(max(y0, y1)))
        self.accept()
