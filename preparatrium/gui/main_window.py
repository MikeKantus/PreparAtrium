# gui/main_window.py
# Main application window for PreparAtrium, integrating AFM loader, video display, drift correction, and kymograph analysis panels.
from PySide6.QtWidgets import (
    QWidget, QMainWindow, QVBoxLayout, QHBoxLayout, QFrame,
    QSplitter, QLabel, QPushButton, QSizePolicy, 
)
from PySide6.QtCore import Qt, QPropertyAnimation, QEasingCurve

from preparatrium.gui.afm_loader import AFMLoaderWidget
from preparatrium.gui.drift_panel import DriftWindow
from preparatrium.core.kymograph.model import KymoModel
from preparatrium.gui.kymo_canvas import KymoCanvas
from preparatrium.gui.kymo_panel import KymoPanel# asegúrate de tener este archivo
from PySide6.QtGui import QPainter

class MainWindow(QMainWindow):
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

    def animate_right_panel(self):
        self.right_panel.show()

        # Animación del panel derecho
        anim_right = QPropertyAnimation(self.right_panel, b"maximumWidth")
        anim_right.setDuration(5000)
        anim_right.setStartValue(0)
        anim_right.setEndValue(350)
        anim_right.setEasingCurve(QEasingCurve.OutCubic)
        anim_right.start()

        # Animación del panel central (ligero ajuste)
        anim_center = QPropertyAnimation(self.center_panel, b"maximumWidth")
        anim_center.setDuration(5000)
        anim_center.setStartValue(900)
        anim_center.setEndValue(800)
        anim_center.setEasingCurve(QEasingCurve.OutCubic)
        anim_center.start()

        # Ajuste final del splitter (sin animación)
        self.splitter_main.setSizes([450, 800, 350])
        self.setMinimumSize(768, 512)
        self.resize(1536, 1024)

    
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

    def open_drift_panel(self):
        if self.afm_stack is None:
            self.video_label.setText("Load and send an AFM stack first")
            return

        # Stop the video if it exists
        if hasattr(self, "video_timer"):
            self.video_timer.stop()

        # Create the drift widget if it doesn't exist, or update if it already existed
        if self.drift_widget is None:
            self.drift_widget = DriftWindow(self.afm_stack, self.afm_meta)
            # Lo añadimos al right_panel layout
            self.right_panel.layout().addWidget(self.drift_widget, 1)
        else:
            self.drift_widget.reset_and_load_stack(self.afm_stack, self.afm_meta)

        # --- 1) Hide/collapse the left panel (loader) and add return button ---
        if not hasattr(self, "_loader_hidden") or not self._loader_hidden:
            # hide loader
            self.loader.hide()

            # create vertical button
            self._return_btn_vertical = VerticalButton("\u23ce")
            self._return_btn_vertical.setToolTip("Return to AFM Loader")
            self._return_btn_vertical.clicked = self.close_drift_panel

            # Keep the loader in the layout so its geometry is restored when
            # the drift panel closes.
            left_layout = self.left_panel.layout()

            # Add the return button below the hidden loader.
            left_layout.addWidget(self._return_btn_vertical)

            self._loader_hidden = True


        # --- 2) Replace the central panel with a button (hide preview) ---
        # Hide video controls and show large return button in the center
        self.center_panel.hide()  # hide the entire central panel
        # --- 3) Show drift widget and adjust sizes so it occupies most space ---
        self.right_panel.setMaximumWidth(max(1, self.width()))
        self.right_panel.show()
        self.drift_widget.show()

        # Calculate sizes in pixels according to the current window width
        total_w = max(1, self.width())
        left_w = max(1, int(total_w * 0.05))   # 5%
        center_w = 0                           # colapsado
        right_w = max(1, total_w - left_w - center_w)  # 95%

        # Right panel animation: adjust maximumWidth to the calculated width
        anim_right = QPropertyAnimation(self.right_panel, b"maximumWidth")
        anim_right.setDuration(700)
        anim_right.setStartValue(self.right_panel.maximumWidth() or 1500)
        anim_right.setEndValue(right_w)
        anim_right.setEasingCurve(QEasingCurve.OutCubic)
        anim_right.start()

        # Central panel animation (collapse it)
        anim_center = QPropertyAnimation(self.center_panel, b"maximumWidth")
        anim_center.setDuration(700)
        anim_center.setStartValue(self.center_panel.maximumWidth() or 10)
        anim_center.setEndValue(0)
        anim_center.setEasingCurve(QEasingCurve.OutCubic)
        anim_center.start()

        # Final adjustment of the splitter: left 5%, center 0, right 95%
        # Qt expects values in pixels; we pass the calculated list.
        total_w = max(1, self.width())
        left_w = max(int(total_w * 0.05), 140)   # 5% pero al menos 140 px para contener botones
        center_w = 0
        right_w = max(1, total_w - left_w - center_w)
        self.splitter_main.setStretchFactor(0, 0)
        self.splitter_main.setStretchFactor(1, 0)
        self.splitter_main.setStretchFactor(2, 100)

        self.splitter_main.setSizes([left_w, center_w, right_w])
        self._freeze_ratio = True
        # Let the drift videos reach the top edge of the window.
        self._container_layout.setContentsMargins(0, 0, 0, 0)



        # Hide original right panel buttons (if any)
        for i in range(self.right_panel.layout().count()):
            widget = self.right_panel.layout().itemAt(i).widget()
            if isinstance(widget, QPushButton) and widget is not self.drift_widget:
                widget.hide()

        # Ensure video controls are hidden
        for b in (self.btn_prev, self.btn_play, self.btn_pause, self.btn_next):
            b.hide()


    def close_drift_panel(self):
        # Hide drift widget
        if self.drift_widget is not None:
            self.drift_widget.hide()

        # Restore the loader-only layout.
        left_w, center_w, right_w = max(1, self.width()), 0, 0

        anim_right = QPropertyAnimation(self.right_panel, b"maximumWidth")
        anim_right.setDuration(700)
        anim_right.setStartValue(self.right_panel.maximumWidth())
        anim_right.setEndValue(0)
        anim_right.setEasingCurve(QEasingCurve.OutCubic)
        anim_right.start()

        anim_center = QPropertyAnimation(self.center_panel, b"maximumWidth")
        anim_center.setDuration(700)
        anim_center.setStartValue(self.center_panel.maximumWidth())
        anim_center.setEndValue(0)
        anim_center.setEasingCurve(QEasingCurve.OutCubic)
        anim_center.start()

        # Restore splitter sizes immediately so the loader can relayout.
        self.splitter_main.setSizes([left_w, center_w, right_w])
        self.center_panel.hide()
        self.right_panel.hide()
        self._freeze_ratio = False
        self._container_layout.setContentsMargins(self._container_default_margins)


        # Restore loader (left panel)
        if hasattr(self, "_loader_hidden") and self._loader_hidden:
            # remove added return buttons
            try:
                self.left_panel.layout().removeWidget(self._return_btn_vertical)
                self._return_btn_vertical.deleteLater()
            except Exception:
                pass

            # Show the loader again in its original layout position.
            self.loader.show()
            self.loader.updateGeometry()
            self.left_panel.layout().invalidate()
            self.left_panel.layout().activate()
            self._loader_hidden = False

        # Restore video controls
        for b in (self.btn_prev, self.btn_play, self.btn_pause, self.btn_next):
            b.show()

        # Restore right panel buttons
        for i in range(self.right_panel.layout().count()):
            widget = self.right_panel.layout().itemAt(i).widget()
            if isinstance(widget, QPushButton):
                widget.show()

        # Resume video if timer existed
        if hasattr(self, "video_timer"):
            self.video_timer.start()



    # ============================================================
    #                   PANEL DE KYMOGRAMAS (DESPLEGABLE)
    # ============================================================

    def open_kymo_panel(self):
        from preparatrium.core.io.metadata import extend_meta_with_stack_info
        meta_ext = extend_meta_with_stack_info(self.afm_meta, self.afm_stack)
        self.kymo_panel = KymoPanel(self.afm_stack, meta_ext)

        if self.afm_stack is None:
            self.video_label.setText("Load and send an AFM stack first")
            return

        if self.kymo_panel is None:
            self.kymo_panel = KymoPanel(self.afm_stack, self.afm_meta)
            self.kymo_panel.setParent(self.right_panel)
            self.right_panel.layout().addWidget(self.kymo_panel)

            back_btn = QPushButton("Back to video")
            back_btn.clicked.connect(self.close_kymo_panel)
            self.right_panel.layout().addWidget(back_btn)

        self.kymo_panel.show()

        animation = QPropertyAnimation(self.splitter_main, b"sizes")
        animation.setDuration(700)
        animation.setStartValue(self.splitter_main.sizes())
        animation.setEndValue([200, 400, 800])
        animation.setEasingCurve(Qt.EasingCurve.OutCubic)
        animation.start()

    def close_kymo_panel(self):
        self.kymo_panel.hide()

        animation = QPropertyAnimation(self.splitter_main, b"sizes")
        animation.setDuration(700)
        animation.setStartValue(self.splitter_main.sizes())
        animation.setEndValue([350, 800, 350])
        animation.setEasingCurve(Qt.EasingCurve.OutCubic)
        animation.start()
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
        print("Vertical button clicked")

