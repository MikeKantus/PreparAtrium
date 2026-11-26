"""Vertical (rotated text) button used by the main window's side panels.

Moved from preparatrium/gui/main_window.py during the reorganization (code unchanged).
"""
from PySide6.QtWidgets import QLabel
from PySide6.QtCore import Qt
from PySide6.QtGui import QPainter


import logging

logger = logging.getLogger(__name__)


class VerticalButton(QLabel):
    def __init__(self, text, parent=None):
        super().__init__(parent)
        self.setText(text)
        self.setAlignment(Qt.AlignCenter)
        self.setFixedWidth(40)
        self.setFixedHeight(200)
        self.setStyleSheet("""
            QLabel {
                background-color: rgba(40,40,40,180);
                border: 1px solid rgba(255,255,255,120);
                border-radius: 6px;
                color: white;
                font-weight: bold;
                padding: 6px;
            }
        """)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.translate(self.width()/2, self.height()/2)
        painter.rotate(90)
        painter.translate(-self.height()/2, -self.width()/2)
        super().paintEvent(event)

    def mousePressEvent(self, event):
        self.clicked()

    def clicked(self):
        logger.info("Vertical button clicked")
