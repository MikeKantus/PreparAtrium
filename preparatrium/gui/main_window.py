# gui/main_window.py
# Main application window for PreparAtrium, integrating AFM loader, video display, drift correction, and kymograph analysis panels.
from PySide6.QtWidgets import (
    QWidget, QMainWindow, QVBoxLayout, QHBoxLayout, QFrame,
    QSplitter, QLabel, QPushButton, QSizePolicy, 
)
from PySide6.QtCore import Qt, QPropertyAnimation, QEasingCurve

from preparatrium.gui.loader.loader_panel import AFMLoaderWidget
from preparatrium.gui.drift.drift_panel import DriftWindow
from preparatrium.core.kymograph.model import KymoModel
from preparatrium.gui.kymograph.kymo_canvas import KymoCanvas
from preparatrium.gui.kymograph.kymo_panel import KymoPanel# asegúrate de tener este archivo
from PySide6.QtGui import QPainter
from preparatrium.gui.widgets.vertical_button import VerticalButton
from preparatrium.gui.panel_switching import PanelSwitchingMixin

class MainWindow(PanelSwitchingMixin, QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("PreparAtrium – Temple Edition")
        self.setMinimumSize(1100, 650)
        # ============================================================
        #                   OVERLAY PARA DRIFT
        # ============================================================

        self.overlay = QWidget(self)
        self.overlay.setObjectName("overlay")
        self.overlay.hide()  # oculto al inicio

        overlay_layout = QVBoxLayout(self.overlay)
        overlay_layout.setContentsMargins(50, 50, 50, 50)  # margen opcional
        self.overlay_layout = overlay_layout

        # ============================================================
        #                   Main splitter (3 panels)
        # ============================================================

        self.splitter_main = QSplitter(Qt.Horizontal)
        self.splitter_main.setHandleWidth(4)

        # ============================================================
        #                   Left panel — File browser
        # ============================================================

        self.left_panel = QFrame()
        self.left_panel.setFrameShape(QFrame.StyledPanel)
        left_layout = QVBoxLayout(self.left_panel)

        self.loader = AFMLoaderWidget(main_window=self)
        self.loader.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(self.loader)

        # ============================================================
        #                   Central panel — Video area
        # ============================================================
        # ============================================================

        self.center_panel = QFrame()
        self.center_panel.setFrameShape(QFrame.StyledPanel)
        center_layout = QVBoxLayout(self.center_panel)

        self.video_label = QLabel("Video area")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        controls = QHBoxLayout()
        btn_prev = QPushButton("⟵")
        btn_play = QPushButton("▶")
        btn_pause = QPushButton("⏸")
        btn_next = QPushButton("⟶")

        self.btn_prev = btn_prev
        self.btn_play = btn_play
        self.btn_pause = btn_pause
        self.btn_next = btn_next


        for b in (btn_prev, btn_play, btn_pause, btn_next):
            b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            controls.addWidget(b)

        center_layout.addWidget(self.video_label, stretch=5)
        center_layout.addLayout(controls, stretch=1)

        # ============================================================
        #                   Right panel — Tools panel
        # ============================================================

        self.right_panel = QFrame()
        self.right_panel.setFrameShape(QFrame.StyledPanel)
        right_layout = QVBoxLayout(self.right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)

        btn_drift = QPushButton("Process drift")
        btn_drift.clicked.connect(self.open_drift_panel)

        btn_kymo = QPushButton("Kymograph analysis")
        btn_kymo.clicked.connect(self.open_kymo_panel)

        btn_export = QPushButton("Export metadata")

        right_layout.addWidget(btn_drift)
        right_layout.addWidget(btn_kymo)
        right_layout.addWidget(btn_export)

        # ============================================================
        #                   ADD PANELS TO SPLITTER
        # ============================================================

        self.splitter_main.addWidget(self.left_panel)
        self.splitter_main.addWidget(self.center_panel)
        self.splitter_main.addWidget(self.right_panel)

        # The loader is the initial and normal view; the other panels are
        # opened only for the corresponding analysis workflows.
        self.splitter_main.setSizes([1400, 0, 0])

        # ============================================================
        #                   MAIN CONTAINER
        # ============================================================

        container = QWidget()
        container.setObjectName("veil")
        container_layout = QVBoxLayout(container)
        self._container_layout = container_layout
        self._container_default_margins = container_layout.contentsMargins()

        container_layout.addWidget(self.splitter_main, stretch=8)
        
        self.setCentralWidget(container)
        # ============================================================
        #                   BACKGROUND OF THE WINDOW
        # ============================================================
        import os
        from PySide6.QtGui import QPixmap
        self._bg_pixmap = QPixmap(
            os.path.join(os.path.dirname(__file__), "assets", "Preparatrium_bg.png")
        )

        self.setStyleSheet("")


        # ============================================================
        #                   BACKGROUND OPACITY LAYER
        # ============================================================

        opacity_layer = QWidget(self)
        opacity_layer.setObjectName("opacity_layer")
        opacity_layer.lower()

        # ============================================================
        #                   HIDE PANELS AT START
        # ============================================================

        self.center_panel.hide()
        self.right_panel.hide()
        
        # ============================================================
        #                   VARIABLES FOR DRIFT AND KYMO
        # ============================================================

        self.afm_stack = None
        self.afm_meta = None

        self.drift_widget = None
        self.kymo_panel = None
        # ============================================================
        #                   WHITE COLOR
        # ============================================================


        self.setStyleSheet(self.styleSheet() + """
            QWidget#veil { background-color: rgba(18, 19, 24, 190); }
            QLabel {
                color: white;
                font-weight: bold;
            }
        """)


    # ============================================================
    #                   MAINWINDOW METHODS
    # ============================================================

    def load_afm(self, stack, meta):
        """Recibe el vídeo desde AFMLoaderWidget."""
        self.afm_stack = stack
        self.afm_meta = meta

        self.video_label.setText("AFM stack loaded — ready for analysis")

        # Keep the loader as the full-width normal view. The analysis panels
        # are opened explicitly by the user when needed.
        self.center_panel.hide()
        self.right_panel.hide()
        self.splitter_main.setSizes([max(1, self.width()), 0, 0])
        print("MAINWINDOW.load_afm: received stack =", 
            None if stack is None else stack.shape)
        print("MAINWINDOW.load_afm: received meta keys =", list(meta.keys()))


    # ============================================================
    #                   RIGHT PANEL ANIMATION
    # ============================================================


    # ============================================================
    #                   DRIFT PANEL (DROPDOWN)
    # ============================================================
    def paintEvent(self, event):
        # Background scaled to cover the whole window (cropped, not distorted).
        pm = getattr(self, "_bg_pixmap", None)
        if pm is not None and not pm.isNull():
            scaled = pm.scaled(self.size(), Qt.KeepAspectRatioByExpanding,
                               Qt.SmoothTransformation)
            x = (self.width() - scaled.width()) // 2
            y = (self.height() - scaled.height()) // 2
            painter = QPainter(self)
            painter.drawPixmap(x, y, scaled)
            painter.end()
        else:
            super().paintEvent(event)


    # ============================================================
    #                   PANEL DE KYMOGRAMAS (DESPLEGABLE)
    # ============================================================


