"""Shared look for every PreparAtrium window: dark Fusion palette, gold accents, uniform controls."""
from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QBoxLayout,
    QComboBox,
    QGridLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QWidget,
)

GOLD = "#bfa76f"
GOLD_LIGHT = "#d8c48a"

APP_STYLE = f"""
* {{ font-family: "Segoe UI", "Inter", "Helvetica Neue", sans-serif; font-size: 10pt; }}

QLabel {{ background: transparent; }}

QPushButton, QToolButton {{
    background-color: #2f323a; color: #ece6d2; border: 1px solid #4a4d57;
    border-radius: 6px; padding: 5px 14px; min-height: 22px;
}}
QPushButton:hover, QToolButton:hover {{ background-color: #3a3e49; border-color: {GOLD}; }}
QPushButton:pressed, QToolButton:pressed {{ background-color: #23252b; }}
QPushButton:checked {{ background-color: {GOLD}; color: #15161a; border-color: {GOLD_LIGHT}; }}
QPushButton:disabled, QToolButton:disabled {{ background-color: #25272d; color: #7a7a7a; border-color: #33353c; }}
QTableWidget QPushButton, QTableView QPushButton {{ min-height: 0px; padding: 1px 6px; }}

QGroupBox {{
    border: 1px solid #3d4049; border-radius: 8px; margin-top: 14px;
    padding: 12px 8px 8px 8px; font-weight: 600;
}}
QGroupBox::title {{ subcontrol-origin: margin; left: 12px; padding: 0 6px; color: {GOLD_LIGHT}; }}

QTabWidget::pane {{ border: 1px solid #3d4049; border-radius: 6px; top: -1px; }}
QTabBar::tab {{
    padding: 6px 16px; background: #25272d; border: 1px solid #3d4049; border-bottom: none;
    border-top-left-radius: 6px; border-top-right-radius: 6px; margin-right: 2px;
}}
QTabBar::tab:selected {{ background: #343741; color: {GOLD_LIGHT}; }}
QTabBar::tab:hover {{ border-color: {GOLD}; }}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: #15161a; border: 1px solid #444752; border-radius: 5px;
    padding: 2px 6px; min-height: 22px; selection-background-color: {GOLD};
    selection-color: #15161a;
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border-color: {GOLD}; }}
QComboBox::drop-down {{ width: 22px; border: none; }}
QComboBox QAbstractItemView {{
    background: #1c1d22; border: 1px solid #444752; selection-background-color: #5a4d2c;
}}

QCheckBox {{ spacing: 6px; }}
QCheckBox::indicator {{
    width: 16px; height: 16px; border: 1px solid #6b6e78; border-radius: 4px; background: #15161a;
}}
QCheckBox::indicator:hover {{ border-color: {GOLD}; }}
QCheckBox::indicator:checked {{ background: {GOLD}; border-color: {GOLD_LIGHT}; }}
QCheckBox::indicator:disabled {{ background: #25272d; border-color: #3d4049; }}

QLabel#panelTitle {{ color: {GOLD_LIGHT}; font-weight: 600; font-size: 11pt; padding: 2px 0; }}

QSlider::groove:horizontal {{ height: 4px; background: #3d4049; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: #8f7f52; border-radius: 2px; }}
QSlider::handle:horizontal {{
    background: {GOLD}; width: 14px; margin: -6px 0; border-radius: 7px;
}}
QSlider::handle:horizontal:hover {{ background: {GOLD_LIGHT}; }}
QSlider::groove:vertical {{ width: 4px; background: #3d4049; border-radius: 2px; }}
QSlider::handle:vertical {{ background: {GOLD}; height: 14px; margin: 0 -6px; border-radius: 7px; }}

QTableWidget, QTableView, QListWidget {{
    background: #15161a; alternate-background-color: #1b1d22; gridline-color: #2d2f36;
    border: 1px solid #3d4049; border-radius: 6px;
    selection-background-color: #5a4d2c; selection-color: #ffffff;
}}
QHeaderView::section {{
    background: #2b2d34; color: {GOLD_LIGHT}; padding: 4px 6px; border: none;
    border-right: 1px solid #3d4049; border-bottom: 1px solid #3d4049; font-weight: 600;
}}

QProgressBar {{
    border: 1px solid #3d4049; border-radius: 6px; text-align: center;
    background: #15161a; min-height: 16px;
}}
QProgressBar::chunk {{ background: {GOLD}; border-radius: 5px; }}

QScrollArea {{ border: none; }}
QScrollBar:vertical {{ background: transparent; width: 12px; margin: 0; }}
QScrollBar::handle:vertical {{ background: #4a4d57; border-radius: 5px; min-height: 28px; }}
QScrollBar::handle:vertical:hover {{ background: {GOLD}; }}
QScrollBar:horizontal {{ background: transparent; height: 12px; margin: 0; }}
QScrollBar::handle:horizontal {{ background: #4a4d57; border-radius: 5px; min-width: 28px; }}
QScrollBar::handle:horizontal:hover {{ background: {GOLD}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0px; height: 0px; }}

QSplitter::handle {{ background: #2b2d34; }}
QToolTip {{ background: #23252b; color: #ece6d2; border: 1px solid {GOLD}; padding: 4px; }}
QToolBar {{ background: #23252b; border: none; spacing: 4px; }}
"""

PREVIEW_STYLE = "background: #111318; border: 1px solid #3d4049; border-radius: 8px;"
MIN_BUTTON_HEIGHT = 30


def section_title(text):
    """Centered gold heading used above each panel."""
    label = QLabel(text)
    label.setObjectName("panelTitle")
    label.setAlignment(Qt.AlignCenter)
    return label


def _dark_palette():
    p = QPalette()
    c = QColor
    roles = {
        QPalette.Window: "#1e1f24", QPalette.WindowText: "#e6e1d3", QPalette.Base: "#15161a",
        QPalette.AlternateBase: "#1b1d22", QPalette.Text: "#e6e1d3", QPalette.Button: "#2f323a",
        QPalette.ButtonText: "#ece6d2", QPalette.ToolTipBase: "#23252b",
        QPalette.ToolTipText: "#ece6d2", QPalette.Highlight: GOLD,
        QPalette.HighlightedText: "#15161a", QPalette.BrightText: "#ffffff",
        QPalette.Link: GOLD_LIGHT,
    }
    for role, color in roles.items():
        p.setColor(role, c(color))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        p.setColor(QPalette.Disabled, role, c("#7a7a7a"))
    return p


def _layouts(layout):
    """Yield a layout and every layout nested inside it."""
    yield layout
    for i in range(layout.count()):
        sub = layout.itemAt(i).layout()
        if sub is not None:
            yield from _layouts(sub)


def _equalize_buttons(layout):
    buttons = [it.widget() for it in (layout.itemAt(i) for i in range(layout.count()))
               if it.widget() is not None and isinstance(it.widget(), (QPushButton, QToolButton))]
    buttons = [b for b in buttons if b.minimumWidth() != b.maximumWidth()]  # skip fixed-size ones
    if not buttons:
        return
    height = max([MIN_BUTTON_HEIGHT] + [b.minimumHeight() for b in buttons])
    for b in buttons:
        b.ensurePolished()
        b.setMinimumHeight(height)
    widths = [b.sizeHint().width() for b in buttons]
    # Same width for similar labels; keep each button's own width when labels differ a lot.
    uniform = len(buttons) > 1 and max(widths) <= 1.6 * min(widths)
    for b, w in zip(buttons, widths):
        b.setMinimumWidth(max(widths) if uniform else w)
        if len(buttons) > 1 and isinstance(layout, (QBoxLayout, QGridLayout)):
            b.setSizePolicy(QSizePolicy.Expanding, b.sizePolicy().verticalPolicy())
    if isinstance(layout, QGridLayout) and layout.columnCount() == 2:
        _span_lonely_buttons(layout, buttons)


def _span_lonely_buttons(grid, buttons):
    """A button alone in the last column-0 cell of a 2-column grid spans both columns."""
    cells = {}
    for i in range(grid.count()):
        row, col, rs, cs = grid.getItemPosition(i)
        cells.setdefault(row, []).append((col, cs, grid.itemAt(i).widget()))
    for row, items in cells.items():
        if len(items) == 1 and items[0][0] == 0 and items[0][1] == 1 and items[0][2] in buttons:
            b = items[0][2]
            grid.removeWidget(b)
            grid.addWidget(b, row, 0, 1, 2)


def polish_widget(w):
    """Uniform buttons, readable combo boxes and framed image previews for one widget."""
    layout = w.layout()
    if layout is not None:
        for lay in _layouts(layout):
            _equalize_buttons(lay)
    for combo in w.findChildren(QComboBox):
        combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        combo.view().setMinimumWidth(combo.view().sizeHintForColumn(0) + 30)
    for label in w.findChildren(QLabel):
        if label.sizePolicy().horizontalPolicy() == QSizePolicy.Ignored:
            label.setStyleSheet(PREVIEW_STYLE)
            label.setAlignment(Qt.AlignCenter)


def polish_tree(root):
    polish_widget(root)
    for child in root.findChildren(QWidget):
        if child.layout() is not None:
            polish_widget(child)


class _Polisher(QObject):
    """Polish each widget the first time it is shown (also covers lazily opened panels)."""

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Show and isinstance(obj, QWidget) and not obj.property("_pa_polished"):
            obj.setProperty("_pa_polished", True)
            if obj.layout() is not None:
                polish_widget(obj)
            if obj.isWindow():
                self._fit_to_screen(obj)
        return False

    @staticmethod
    def _fit_to_screen(win):
        screen = win.screen()
        if screen is None:
            return
        avail = screen.availableGeometry()
        w, h = min(win.width(), avail.width() - 20), min(win.height(), avail.height() - 40)
        if (w, h) != (win.width(), win.height()):
            win.resize(w, h)


def apply_theme(app: QApplication):
    app.setStyle("Fusion")
    app.setPalette(_dark_palette())
    app.setFont(QFont("Segoe UI", 10))
    app.setStyleSheet(APP_STYLE)
    app._pa_polisher = _Polisher(app)
    app.installEventFilter(app._pa_polisher)
