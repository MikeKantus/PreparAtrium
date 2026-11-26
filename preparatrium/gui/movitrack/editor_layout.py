"""Mask editor layout: the control column, viewer, bottom canvas and result columns (from _build_ui).

Part of MaskEditorDialog: methods split from gui/movitrack_mask_editor.py during the reorganization (code unchanged).
"""
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QPushButton, QScrollArea, QSlider, QVBoxLayout, QWidget
from preparatrium.core.annotations import COLOR_PALETTES


class EditorLayoutMixin:
    """Mask editor layout: the control column, viewer, bottom canvas and result columns (from _build_ui)."""

    def _build_actions_box(self):
        actions = QGroupBox("Actions")
        ag = QGridLayout(actions)
        for i, (text, fn) in enumerate([
            ("Detect polymers (this frame)", self._detect),
            ("Finish path", self._finish_path),
            ("Cut selected", self._cut_selected),
            ("Join selected (2)", self._join_selected),
            ("Delete selected", self._delete_selected),
            ("Re-measure", self._remeasure_all),
            ("Undo mask edit", self._undo_mask),
            ("Export CSV (saved)", self._export_csv),
        ]):
            b = QPushButton(text)
            b.clicked.connect(fn)
            ag.addWidget(b, i // 2, i % 2)

        self.btn_apply = QPushButton("Apply masks")
        self.btn_apply_sel = QPushButton("Apply selected polymers as masks")
        self.btn_apply.clicked.connect(self._apply_mask)
        self.btn_apply_sel.clicked.connect(self._apply_selected_as_mask)
        return actions

    def _build_left_column(self, actions, modes, params, seg, seg_btns, temporal):
        left = QVBoxLayout()
        left.addWidget(seg)
        left.addWidget(self.hist_canvas)
        left.addLayout(seg_btns)
        left.addWidget(temporal)
        left.addWidget(params)
        left.addWidget(modes)
        left.addWidget(actions)
        left.addWidget(self.btn_apply)
        left.addWidget(self.btn_apply_sel)
        left_inner = QWidget()
        left_inner.setLayout(left)
        left_w = QScrollArea()
        left_w.setWidget(left_inner)
        left_w.setWidgetResizable(True)
        left_w.setFixedWidth(430)
        return left_w

    def _build_viewer(self):
        # Frame viewer (top: frame with mask overlay, bottom: masked frame, shared zoom)
        self.fig = Figure(figsize=(6, 8))
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.ax = self.fig.add_subplot(211)
        self.ax_masked = self.fig.add_subplot(212, sharex=self.ax, sharey=self.ax)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.canvas.mpl_connect("button_press_event", self._on_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_release_event", self._on_release)
        self._view = None

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, self.n_frames - 1)
        self.slider.valueChanged.connect(self._set_frame)
        self.btn_play = QPushButton("Play")
        self.btn_play.setCheckable(True)
        self.btn_play.toggled.connect(self._toggle_play)
        self.frame_label = QLabel(f"Frame 0 / {self.n_frames - 1}")
        self.combo_color_palette = QComboBox()
        self.combo_color_palette.addItems(list(COLOR_PALETTES))
        self.combo_color_palette.currentIndexChanged.connect(self._change_palette)
        slider_row = QHBoxLayout()
        slider_row.addWidget(self.btn_play)
        slider_row.addWidget(self.slider, 1)
        slider_row.addWidget(self.frame_label)
        slider_row.addWidget(QLabel("Video palette"))
        slider_row.addWidget(self.combo_color_palette)
        return slider_row

    def _build_bottom_canvas(self, slider_row):
        # Bottom canvas: selected profile, or mask area / object count over time
        self.pfig = Figure(figsize=(6, 2.2))
        self.pcanvas = FigureCanvasQTAgg(self.pfig)
        self.pcanvas.mpl_connect("button_press_event", self._on_timeline_click)

        center = QVBoxLayout()
        center.addWidget(self.toolbar)
        center.addWidget(self.canvas, 4)
        center.addLayout(slider_row)
        center.addWidget(self.pcanvas, 1)
        center_w = QWidget()
        center_w.setLayout(center)
        return center_w

    def _build_root(self, center_w, left_w, tabs):
        root = QHBoxLayout(self)
        root.addWidget(left_w)
        root.addWidget(center_w, 1)
        root.addWidget(tabs)
        self._update_param_states()
