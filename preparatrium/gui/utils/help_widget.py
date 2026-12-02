from PySide6.QtWidgets import QPushButton, QToolTip
from PySide6.QtCore import Qt


class HelpIcon(QPushButton):
    """Help icon button with transparent background and white border."""
    
    def __init__(self, help_text, parent=None):
        super().__init__("?", parent)
        self.setMaximumWidth(20)
        self.setMaximumHeight(20)
        self.setStyleSheet("""
            QPushButton {
                background-color: transparent;
                color: white;
                border: 2px solid white;
                border-radius: 10px;
                font-weight: bold;
                font-size: 10px;
                padding: 0px;
            }
            QPushButton:hover {
                background-color: rgba(255, 255, 255, 0.1);
            }
        """)
        self.setToolTip(help_text)
        self.setCursor(Qt.PointingHandCursor)

