"""Main window panel switching: open / close the drift and kymograph panels, right-panel animation.

Part of MainWindow: methods split from gui/main_window.py during the reorganization (code unchanged).
"""
from PySide6.QtWidgets import QPushButton
from PySide6.QtCore import Qt, QPropertyAnimation, QEasingCurve
from preparatrium.gui.drift.drift_panel import DriftWindow
from preparatrium.gui.kymograph.kymo_panel import KymoPanel# asegúrate de tener este archivo
from preparatrium.gui.widgets.vertical_button import VerticalButton


class PanelSwitchingMixin:
    """Main window panel switching: open / close the drift and kymograph panels, right-panel animation."""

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
