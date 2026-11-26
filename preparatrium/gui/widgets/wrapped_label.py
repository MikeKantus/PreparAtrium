"""QLabel that wraps long text without widening its parent.

Moved unchanged from preparatrium.core.ui_utils during the reorganization.
"""
from PySide6.QtCore import QSize
from PySide6.QtWidgets import QLabel, QSizePolicy


class WrappedLabel(QLabel):
    """Word-wrapped label that does not force its parent wider."""

    def __init__(self, text=""):
        super().__init__()
        self.setWordWrap(True)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.setText(text)

    def setText(self, text):
        for ch in ("\\", "/", "_", "-", "."):
            text = text.replace(ch, ch + "\u200b")
        super().setText(text)

    def minimumSizeHint(self):
        return QSize(0, super().minimumSizeHint().height())
