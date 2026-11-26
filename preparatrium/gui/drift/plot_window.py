"""Small matplotlib window used by the drift panel to plot the estimated drift.

Moved from preparatrium/gui/drift/drift_panel.py during the reorganization (code unchanged).
"""
import matplotlib.pyplot as plt
import io
from PySide6.QtWidgets import QLabel, QVBoxLayout, QDialog
from PySide6.QtGui import QPixmap, QImage
from PySide6.QtCore import Qt


class PlotWindow(QDialog):
    def __init__(self, drifts, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Drift plot")
        self.resize(600, 400)

        # Create a Matplotlib figure and render it into a PNG buffer.
        fig, ax = plt.subplots()
        ax.plot(drifts[:, 1], label="dx")
        ax.plot(drifts[:, 0], label="dy")
        ax.set_xlabel("Frame")
        ax.set_ylabel("Drift (pixels)")
        ax.legend()
        fig.tight_layout()

        buf = io.BytesIO()
        fig.canvas.print_png(buf)
        buf.seek(0)
        img = QImage.fromData(buf.getvalue())
        pix = QPixmap.fromImage(img)

        # Show the plot in a QLabel inside a QDialog (without plt.show()).
        label = QLabel(self)
        label.setPixmap(pix.scaled(self.width(), self.height(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

        layout = QVBoxLayout(self)
        layout.addWidget(label)
        self.setLayout(layout)

        # Close the Matplotlib figure to release memory.
        plt.close(fig)
