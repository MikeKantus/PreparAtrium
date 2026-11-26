"""Mask editor, polymer detection and profile measurement for MoviTrack.

Each frame has its own mask (segmented per frame, then editable by hand). The editor returns
the full (frames, H, W) mask stack, which MoviTrack uses for heatmaps and vector fields.
"""
import csv
import os

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import curve_fit
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.widgets import RectangleSelector
from skimage.draw import disk as draw_disk
from skimage.morphology import disk

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QButtonGroup, QCheckBox, QComboBox, QDialog, QDoubleSpinBox,
    QFileDialog, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QMessageBox, QProgressDialog,
    QPushButton, QScrollArea, QSlider, QSpinBox, QTableWidget, QTableWidgetItem,
    QTabWidget, QVBoxLayout, QWidget,
)

from preparatrium.core.polymers.measurements import (
    cross_section,
    measure_diameter,
    polyline_length,
    sample_along,
)
from preparatrium.core.polymers.skeleton import (
    cut_mask_along_centerline,
    detect_polymers_from_skeleton,
    draw_centerline_mask,
    join_mask_endpoints,
    clean_centerline,
)
from preparatrium.core.polymers.persistence import persistence_length, persistence_stats
from preparatrium.core.processing.segmentation import (
    BACKGROUNDS, DEFAULT_PARAMS, METHODS, apply_brightness_contrast, segment_frame,
    temporal_majority, temporal_watershed,
)
from preparatrium.gui.movitrack_msd_panel import MsdPanel
from preparatrium.core.session import default_filename, name_from_path
from preparatrium.gui.widgets.file_dialogs import save_dialog
from preparatrium.core.annotations import COLOR_PALETTES
from preparatrium.core.movitrack.particle_vectors import SkeletonDetectionParams

COLORS = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#ffff33", "#a65628", "#f781bf"]
MAX_UNDO = 8
SCOPES = ["This frame", "This frame onwards", "All frames"]


def _display_range(img):
    lo, hi = np.nanpercentile(img, (1, 99))
    return lo, (hi if hi > lo else lo + 1.0)


class MaskEditorDialog(QDialog):
    """Segment every frame, edit the masks, detect polymers and measure profiles."""

    mask_applied = Signal(object)

    def __init__(self, stack, px_x_nm=None, px_y_nm=None, z_amp_nm=None, mask=None,
                 dt_s=None, parent=None, source_filename=None):
        super().__init__(parent)
        self.setWindowTitle("MoviTrack – Mask and profiles")
        self.resize(1800, 950)
        self.dt_s = dt_s
        self.source_filename = source_filename
        self.msd_panel = None

        raw = np.asarray(stack, dtype=np.float32)
        self.n_frames = len(raw)
        self.shape = raw.shape[1:]
        self.frame = 0
        self.calibrated_xy = bool(px_x_nm and px_y_nm)
        self.px_x = float(px_x_nm) if px_x_nm else 1.0
        self.px_y = float(px_y_nm) if px_y_nm else 1.0
        self.px_mean = 0.5 * (self.px_x + self.px_y)
        self.xy_unit = "nm" if self.calibrated_xy else "px"

        # Heights: the AFM stack is already in nm, so keep it as is. Rescaling to the
        # display Z max would distort heights whenever that limit is not the data maximum.
        if z_amp_nm:
            self.height_stack = raw
            self.z_unit = "nm"
        else:
            self.height_stack = raw
            self.z_unit = "a.u."
        self._vrange = _display_range(self.height_stack[::max(1, self.n_frames // 10)])

        self.masks = np.zeros(raw.shape, dtype=bool)
        have_mask = mask is not None
        if have_mask:
            self.masks[:] = np.asarray(mask, dtype=bool)
        self.edited = set()  # frames changed by hand
        self._counts = np.full(self.n_frames, -1)
        self._undo = []
        self.items = []  # measured polymers (auto / manual) and cross-sections
        self.saved = []  # profiles moved to the right-hand column
        self._shown_item = None
        self._uid = 0
        self._pending = []  # points of the path / section being drawn
        self._painting = False
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._next_frame)

        self._build_ui()
        if have_mask:
            self._redraw()
        else:
            self._segment_all()

    @property
    def height_img(self):
        return self.height_stack[self.frame]

    @property
    def mask(self):
        return self.masks[self.frame]

    # ------------------------------------------------------------
    #                           UI
    # ------------------------------------------------------------
    @staticmethod
    def _spin(cls, lo, hi, val, step=None, decimals=None):
        s = cls()
        s.setRange(lo, hi)
        s.setValue(val)
        if step is not None:
            s.setSingleStep(step)
        if decimals is not None:
            s.setDecimals(decimals)
        return s

    @staticmethod
    def _slider(lo, hi, val):
        s = QSlider(Qt.Horizontal)
        s.setRange(lo, hi)
        s.setValue(val)
        return s

    def _build_ui(self):
        d = DEFAULT_PARAMS
        self.cb_bg = QComboBox()
        self.cb_bg.addItems(BACKGROUNDS)
        self.sp_bgsig = self._spin(QDoubleSpinBox, 1.0, 500.0, d["bg_sigma"], 5.0, 0)
        self.sp_sigma = self._spin(QDoubleSpinBox, 0.0, 20.0, d["sigma"], 0.5, 1)
        self.cb_pol = QComboBox()
        self.cb_pol.addItems(["Bright objects", "Dark objects"])
        self.cb_method = QComboBox()
        self.cb_method.addItems(METHODS)
        self.sl_offset = self._slider(-500, 500, 0)  # tenths of % of the data range
        self.lbl_offset = QLabel("+0.0 %")
        self.sl_manual = self._slider(0, 1000, 500)
        self.lbl_manual = QLabel("50.0 %")
        self.sl_bright = self._slider(-100, 100, 0)
        self.lbl_bright = QLabel("+0 %")
        self.sl_contrast = self._slider(10, 500, 100)  # hundredths
        self.lbl_contrast = QLabel("x1.00")
        self.sl_upper = self._slider(0, 1000, 1000)  # tenths of % of the data range
        self.lbl_upper = QLabel("off")
        self.cb_units = QComboBox()
        self.cb_units.addItems(["px", "nm"])
        self.cb_units.currentIndexChanged.connect(self._change_units)
        self.sp_k = self._spin(QDoubleSpinBox, -5.0, 10.0, d["k"], 0.1, 1)
        self.sp_block = self._spin(QSpinBox, 3, 501, d["block"], 2)
        self.sp_hyst = self._spin(QDoubleSpinBox, 0.0, 50.0, d["hyst"], 1.0, 1)
        self.sp_open = self._spin(QSpinBox, 0, 20, d["open"])
        self.sp_close = self._spin(QSpinBox, 0, 20, d["close"])
        self.sp_fill = self._spin(QSpinBox, 0, 100000, d["fill"], 10)
        self.sp_minarea = self._spin(QSpinBox, 0, 100000, d["min_area"], 10)
        self.sp_twin = self._spin(QSpinBox, 1, 31, 1, 2)
        self.check_live = QCheckBox("Live preview on this frame")
        self.check_live.setChecked(True)
        self.check_keep = QCheckBox("Keep manually edited frames")
        self.check_keep.setChecked(True)
        self.check_adapt = QCheckBox("Adapt offset / upper to each frame's distribution")
        self.check_adapt.setChecked(True)
        self.check_watershed = QCheckBox("Adaptive temporal watershed")
        self.check_watershed.setToolTip(
            "Separate touching objects using the previous frame. Without a matching object, "
            "distance peaks are used. Watershed removes boundary pixels from the mask.")
        self.sp_watershed_motion = self._spin(QSpinBox, 0, 100, 5)
        self.sp_watershed_peaks = self._spin(QSpinBox, 1, 100, 8)
        for control in (self.sp_watershed_motion, self.sp_watershed_peaks):
            control.setEnabled(False)
            self.check_watershed.toggled.connect(control.setEnabled)
        self.btn_ws_apply = QPushButton("Apply watershed")
        self.btn_ws_undo = QPushButton("Undo watershed")
        self.btn_ws_apply.setToolTip(
            "Apply the temporal watershed to the frames in the current edit scope (undoable)")
        self.btn_ws_undo.setToolTip("Undo the last watershed / mask edit")
        self.btn_ws_apply.clicked.connect(self._apply_watershed)
        self.btn_ws_undo.clicked.connect(self._undo_watershed)

        seg = QGroupBox("Segmentation")
        g = QGridLayout(seg)
        rows = [
            ("Background", self.cb_bg), ("Background sigma (px)", self.sp_bgsig),
            ("Smoothing sigma (px)", self.sp_sigma), ("Objects", self.cb_pol),
            ("Brightness", self.sl_bright), ("Contrast", self.sl_contrast),
            ("Threshold method", self.cb_method), ("Offset", self.sl_offset),
            ("Manual level", self.sl_manual), ("Upper threshold", self.sl_upper),
            ("k (mean + k*std)", self.sp_k),
            ("Local block (px)", self.sp_block), ("Hysteresis low (%)", self.sp_hyst),
            ("Opening radius", self.sp_open), ("Closing radius", self.sp_close),
            ("Fill holes < (px)", self.sp_fill), ("Min object area (px)", self.sp_minarea),
        ]
        value_labels = {self.sl_offset: self.lbl_offset, self.sl_manual: self.lbl_manual,
                        self.sl_bright: self.lbl_bright, self.sl_contrast: self.lbl_contrast,
                        self.sl_upper: self.lbl_upper}
        for r, (text, w) in enumerate(rows):
            g.addWidget(QLabel(text), r, 0)
            g.addWidget(w, r, 1)
            if w in value_labels:
                g.addWidget(value_labels[w], r, 2)
        btn_reset_bc = QPushButton("Reset brightness / contrast / upper")
        btn_reset_bc.clicked.connect(self._reset_bc)
        g.addWidget(btn_reset_bc, len(rows), 0, 1, 3)
        for w in (self.cb_bg, self.cb_pol, self.cb_method):
            w.currentIndexChanged.connect(self._on_param_changed)
        for w in (self.sp_bgsig, self.sp_sigma, self.sp_k, self.sp_block, self.sp_hyst,
                  self.sp_open, self.sp_close, self.sp_fill, self.sp_minarea,
                  self.sl_offset, self.sl_manual, self.sl_bright, self.sl_contrast, self.sl_upper):
            w.valueChanged.connect(self._on_param_changed)

        self.hist_fig = Figure(figsize=(3.2, 1.5))
        self.hist_canvas = FigureCanvasQTAgg(self.hist_fig)
        self.hist_canvas.setFixedHeight(130)

        seg_btns = QHBoxLayout()
        b1 = QPushButton("Segment this frame")
        b2 = QPushButton("Segment all frames")
        b1.clicked.connect(self._segment_current)
        b2.clicked.connect(self._segment_all)
        seg_btns.addWidget(b1)
        seg_btns.addWidget(b2)

        temporal = QGroupBox("All frames")
        tg = QGridLayout(temporal)
        tg.addWidget(QLabel("Temporal smoothing (frames)"), 0, 0)
        tg.addWidget(self.sp_twin, 0, 1)
        tg.addWidget(self.check_keep, 1, 0, 1, 2)
        tg.addWidget(self.check_adapt, 2, 0, 1, 2)
        tg.addWidget(self.check_live, 3, 0, 1, 2)
        tg.addWidget(self.check_watershed, 4, 0, 1, 2)
        tg.addWidget(QLabel("Max frame motion (px)"), 5, 0)
        tg.addWidget(self.sp_watershed_motion, 5, 1)
        tg.addWidget(QLabel("Fallback peak spacing (px)"), 6, 0)
        tg.addWidget(self.sp_watershed_peaks, 6, 1)
        tg.addWidget(self.btn_ws_apply, 7, 0)
        tg.addWidget(self.btn_ws_undo, 7, 1)

        # Polymer detection / profile parameters and edit scope
        defaults = SkeletonDetectionParams()
        self.sp_minlen = self._spin(QSpinBox, 1, 5000, defaults.min_length_px)
        self.sp_minw = self._spin(QSpinBox, 1, 200, defaults.min_width_px)
        self.sp_maxw = self._spin(QSpinBox, 5, 400, 40)
        self.sp_brush = self._spin(QSpinBox, 1, 100, 5)
        self.cb_scope = QComboBox()
        self.cb_scope.addItems(SCOPES)
        params = QGroupBox("Detection and editing")
        pg = QGridLayout(params)
        r = 0
        pg.addWidget(QLabel("Units"), r, 0)
        pg.addWidget(self.cb_units, r, 1)
        
        for r, (text, w) in enumerate([
            ("Min length (skeleton px)", self.sp_minlen), ("Min width (px)", self.sp_minw),
            ("Max profile width (px)", self.sp_maxw), ("Brush radius (px)", self.sp_brush),
            ("Edits apply to", self.cb_scope),
        ]):
            pg.addWidget(QLabel(text), r, 0)
            pg.addWidget(w, r, 1)
        self.check_branch = QCheckBox("Allow branching")
        self.check_branch.setChecked(defaults.allow_branching)
        self.check_branch.setToolTip("Detect side branches at least as long as 'Min length' and count them (Br column).\nOff: only the longest path is kept.")
        pg.addWidget(self.check_branch, pg.rowCount(), 0, 1, 2)
        self.mode = "navigate"
        modes = QGroupBox("Mouse mode")
        mv = QVBoxLayout(modes)
        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        for key, text in [
            ("navigate", "Navigate (zoom/pan)"),
            ("path", "Trace polymer path (left: add, right/double: finish)"),
            ("section", "Cross-section line (2 clicks)"),
            ("paint", "Paint mask"),
            ("erase", "Erase mask"),
        ]:
            b = QPushButton(text)
            b.setCheckable(True)
            b.setChecked(key == "navigate")
            b.clicked.connect(lambda _=False, k=key: self._set_mode(k))
            self.mode_group.addButton(b)
            mv.addWidget(b)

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

        # Results: measured (left) and saved (right) profiles
        self.table = self._make_table(">>", self._save_item)
        self.saved_table = self._make_table("<<", self._unsave_item)
        self.table.itemSelectionChanged.connect(lambda: self._on_selection("measured"))
        self.saved_table.itemSelectionChanged.connect(lambda: self._on_selection("saved"))
        self.summary_label = QLabel("")
        self.summary_label.setWordWrap(True)
        self.status_label = QLabel("")
        btn_save_all = QPushButton("Save all")
        btn_save_all.clicked.connect(self._save_all_items)        
        
        scroll_measured = QScrollArea()
        scroll_measured.setWidgetResizable(True)
        scroll_measured.setWidget(self.table)
        
        measured_col = QVBoxLayout()
        measured_col.addWidget(QLabel("Measured profiles"))
        measured_col.addWidget(btn_save_all)
        measured_col.addWidget(scroll_measured, 1)

        scroll_saved = QScrollArea()
        scroll_saved.setWidgetResizable(True)
        scroll_saved.setWidget(self.saved_table)
        saved_col = QVBoxLayout()
        saved_col.addWidget(QLabel("Saved profiles"))
        saved_col.addWidget(scroll_saved, 1)
        tables = QVBoxLayout()
        tables.addLayout(measured_col)
        tables.addLayout(saved_col)
        right = QVBoxLayout()
        right.addLayout(tables, 1)
        right.addWidget(self.summary_label)
        right.addWidget(self.status_label)
        right_w = QWidget()
        right_w.setLayout(right)

        self.msd_panel = MsdPanel(self)
        self.msd_panel.changed.connect(self._redraw)
        tabs = QTabWidget()
        tabs.addTab(right_w, "Profiles")
        tabs.addTab(self.msd_panel, "MSD / tracking")
        tabs.setFixedWidth(780)

        root = QHBoxLayout(self)
        root.addWidget(left_w)
        root.addWidget(center_w, 1)
        root.addWidget(tabs)
        self._update_param_states()

    def _make_table(self, button_text, button_slot):
        headers = ["#", "Fr", "Type",
           f"Len ({self.xy_unit})",
           f"Wid ({self.xy_unit})",
           f"H ({self.z_unit})",
           "Hmax",
           f"Lp ({self.xy_unit})",
           f"Lp min ({self.xy_unit})",
           f"Lp max ({self.xy_unit})",
           "Circ",
           "Tort",
           "px",
           "Br",
           ""]

        t = QTableWidget(0, len(headers))
        t.setHorizontalHeaderLabels(headers)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        t.horizontalHeader().setStretchLastSection(False)
        t.setToolTip(f"Len = length, Wid = width, H = mean height ({self.z_unit}), Hmax = max height")
        t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        t.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        t.verticalHeader().setVisible(False)
        t._button = (button_text, button_slot)
        return t

    def _set_frame(self, value):
        self.frame = int(value)
        self.frame_label.setText(f"Frame {self.frame} / {self.n_frames - 1}")
        self._pending = []
        self._redraw()
        self._update_hist()

    def _toggle_play(self, on):
        self.btn_play.setText("Pause" if on else "Play")
        self._timer.start() if on else self._timer.stop()

    def _next_frame(self):
        self.slider.setValue((self.frame + 1) % self.n_frames)

    def _set_mode(self, mode):
        self.mode = mode
        self._pending = []
        self._redraw()

    # ------------------------------------------------------------
    #                      Segmentation
    # ------------------------------------------------------------
    def _params(self):
        return dict(
            background=self.cb_bg.currentText(), bg_sigma=self.sp_bgsig.value(),
            sigma=self.sp_sigma.value(), dark=self.cb_pol.currentIndex() == 1,
            method=self.cb_method.currentText(), offset=self.sl_offset.value() / 10.0,
            k=self.sp_k.value(), manual=self.sl_manual.value() / 10.0, block=self.sp_block.value(),
            hyst=self.sp_hyst.value(), open=self.sp_open.value(), close=self.sp_close.value(),
            fill=self.sp_fill.value(), min_area=self.sp_minarea.value(),
            brightness=float(self.sl_bright.value()), contrast=self.sl_contrast.value() / 100.0,
            upper=self.sl_upper.value() / 10.0)

    def _reset_bc(self):
        for s, v in ((self.sl_bright, 0), (self.sl_contrast, 100), (self.sl_upper, 1000)):
            s.blockSignals(True)
            s.setValue(v)
            s.blockSignals(False)
        self._on_param_changed()

    def _display_img(self):
        """Current frame with the brightness/contrast gain used for segmentation."""
        p = self._params()
        lo, hi = self._vrange
        return apply_brightness_contrast(self.height_img, p["brightness"], p["contrast"], lo, hi)

    def _update_param_states(self):
        m = self.cb_method.currentText()
        self.sl_manual.setEnabled(m == "Manual")
        self.sp_k.setEnabled(m == "Mean + k*std")
        self.sp_block.setEnabled(m == "Local (adaptive)")
        self.sp_hyst.setEnabled(m != "Local (adaptive)")
        self.sp_bgsig.setEnabled(self.cb_bg.currentText() == "Gaussian")

    def _on_param_changed(self, *_):
        self.lbl_offset.setText(f"{self.sl_offset.value() / 10.0:+.1f} %")
        self.lbl_manual.setText(f"{self.sl_manual.value() / 10.0:.1f} %")
        self.lbl_bright.setText(f"{self.sl_bright.value():+d} %")
        self.lbl_contrast.setText(f"x{self.sl_contrast.value() / 100.0:.2f}")
        up = self.sl_upper.value()
        self.lbl_upper.setText("off" if up >= 1000 else f"{up / 10.0:.1f} %")
        self._update_param_states()
        if self.check_live.isChecked():
            self._segment_current()
        else:
            self._redraw()
            self._update_hist()

    def _update_hist(self, info=None):
        if info is None:
            _, info = segment_frame(self.height_img, self._params())
        self.hist_fig.clear()
        ax = self.hist_fig.add_subplot(111)
        ax.hist(info["image"][::2, ::2].ravel(), bins=80, color="gray")
        ax.axvline(info["high"], color="red")
        if info["low"] is not None:
            ax.axvline(info["low"], color="orange", ls="--")
        if info.get("upper") is not None:
            ax.axvline(info["upper"], color="deepskyblue")
        ax.set_yticks([])
        ax.tick_params(labelsize=7)
        self.hist_fig.tight_layout(pad=0.3)
        self.hist_canvas.draw_idle()

    def _set_masks(self, sl, value):
        self.masks[sl] = value
        self._counts[sl] = -1

    def _segment_current(self):
        mask, info = segment_frame(self.height_img, self._params())
        if self.check_watershed.isChecked():
            previous = self.masks[self.frame - 1] if self.frame > 0 else None
            mask, stats = self._temporal_watershed(mask, previous)
            self.status_label.setText(
                f"Watershed: {stats['split_components']} components split; "
                f"{stats['fallback_components']} without history")
        self._set_masks(self.frame, mask)
        self.edited.discard(self.frame)
        self._redraw()
        self._update_hist(info)

    def _segment_all(self):
        p = self._params()
        if self.check_adapt.isChecked():
            # Reference = current frame: the red/blue lines shown in the histogram.
            info = segment_frame(self.height_img, p)[1]
            p["adapt_ref"] = {"offset_sd": info["offset_sd"], "upper_q": info["upper_q"]}
        self._undo.append((slice(None), self.masks.copy()))
        del self._undo[:-MAX_UNDO]
        keep = self.check_keep.isChecked()
        dlg = QProgressDialog("Segmenting frames...", None, 0, self.n_frames, self)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(300)
        new = self.masks.copy()
        todo = [f for f in range(self.n_frames) if not (keep and f in self.edited)]
        for i, f in enumerate(todo):
            new[f] = segment_frame(self.height_stack[f], p)[0]
            dlg.setValue(i)
        smoothed = temporal_majority(new, self.sp_twin.value())
        split_count = fallback_count = 0
        for f in todo:
            mask = smoothed[f]
            if self.check_watershed.isChecked():
                previous = self.masks[f - 1] if f > 0 else None
                mask, stats = self._temporal_watershed(mask, previous)
                split_count += stats["split_components"]
                fallback_count += stats["fallback_components"]
            self._set_masks(f, mask)
            self.edited.discard(f)
        dlg.setValue(self.n_frames)
        self._redraw()
        self._update_hist()
        message = f"Segmented {len(todo)} frames"
        if self.check_watershed.isChecked():
            message += f"; watershed: {split_count} split, {fallback_count} without history"
        self.status_label.setText(message)

    def _temporal_watershed(self, mask, previous):
        return temporal_watershed(mask, previous, motion_radius=self.sp_watershed_motion.value(),
                                  peak_distance=self.sp_watershed_peaks.value())

    def _apply_watershed(self):
        """Apply the temporal watershed to every frame in the current edit scope,
        pushing an undo entry first so 'Undo watershed' reverts exactly this."""
        if not self.check_watershed.isChecked():
            self.check_watershed.setChecked(True)
        frames = list(self._scope_frames())
        if not frames:
            return
        self._push_undo()
        split_count = fallback_count = 0
        for f in frames:
            previous = self.masks[f - 1] if f > 0 else None
            mask, stats = self._temporal_watershed(self.masks[f], previous)
            split_count += stats["split_components"]
            fallback_count += stats["fallback_components"]
            self._set_masks(f, mask)
            self.edited.discard(f)
        self._redraw()
        self._update_hist()
        self.status_label.setText(
            f"Watershed applied to {len(frames)} frame(s): {split_count} split, "
            f"{fallback_count} without history (Undo watershed to revert)")

    def _undo_watershed(self):
        if not self._undo:
            self.status_label.setText("Nothing to undo")
            return
        self._undo_mask()
        self.status_label.setText("Watershed edit undone")

    # ------------------------------------------------------------
    #                      Mask handling
    # ------------------------------------------------------------
    def _scope(self):
        i = self.cb_scope.currentIndex()
        if i == 0:
            return slice(self.frame, self.frame + 1)
        return slice(self.frame, None) if i == 1 else slice(None)

    def _scope_frames(self):
        return range(*self._scope().indices(self.n_frames))

    def _push_undo(self):
        sl = self._scope()
        self._undo.append((sl, self.masks[sl].copy()))
        del self._undo[:-MAX_UNDO]
        self.edited.update(self._scope_frames())

    def _undo_mask(self):
        if not self._undo:
            return
        sl, data = self._undo.pop()
        self._set_masks(sl, data)
        start = sl.start or 0
        if start != self.frame:
            self.slider.setValue(start)
        else:
            self._redraw()

    def _apply_mask(self):
        self.mask_applied.emit(self.masks.copy())
        self.accept()

    def _apply_selected_as_mask(self):
        rows = [self.items[r] for r in self._selected_rows() if self.items[r]["kind"] != "section"]
        if not rows:
            QMessageBox.information(self, "MoviTrack", "Select one or more polymers first.")
            return
        out = np.zeros_like(self.masks)
        for it in rows:
            m = draw_centerline_mask(self.shape, it["centerline"], width=0)
            for b in it.get("branches", []):
                m |= draw_centerline_mask(self.shape, b, width=0)
            width_px = np.nanmean(it["widths"]) / self.px_mean if np.any(np.isfinite(it["widths"])) else 4
            out[it["frame"]] |= ndi.binary_dilation(m, disk(max(1, int(round(width_px / 2)))))
        self.mask_applied.emit(out)
        self.accept()

    # ------------------------------------------------------------
    #                      Polymer handling
    # ------------------------------------------------------------
    def skeleton_detection_params(self):
        return SkeletonDetectionParams(self.sp_minlen.value(), self.sp_minw.value(),
                                       self.check_branch.isChecked())

    def set_skeleton_detection_params(self, params):
        self.sp_minlen.setValue(params.min_length_px)
        self.sp_minw.setValue(params.min_width_px)
        self.check_branch.setChecked(params.allow_branching)

    def _detect(self):
        """Detect polymers in the mask of the displayed frame; replaces earlier auto results there."""
        params = self.skeleton_detection_params()
        found = detect_polymers_from_skeleton(
            self.mask, min_length_px=params.min_length_px, min_width_px=params.min_width_px,
            allow_branching=params.allow_branching)
        self.items = [it for it in self.items
                      if not (it["kind"] == "auto" and it["frame"] == self.frame)]
        for d in found:
            it = self._new_polymer(d["centerline"], "auto")
            it["branches"] = [np.asarray(b, dtype=float) for b in d.get("branches", [])]
            self.items.append(it)
        self._refresh_table()
        self._redraw()
        self.status_label.setText(f"{len(found)} polymers detected in frame {self.frame}")

    def _new_item(self, kind, **fields):
        self._uid += 1
        it = {"kind": kind, "frame": self.frame, "uid": self._uid, **fields}
        self._measure(it)
        return it

    def _new_polymer(self, centerline, kind):
        return self._new_item(kind, centerline=np.asarray(centerline, dtype=float))

    def _measure(self, it):
        img = self.height_stack[it["frame"]]
        if it["kind"] == "section":
            p0, p1 = it["p0"], it["p1"]
            dist_px, vals, fwhm_px, rel_h = cross_section(img, p0, p1)
            len_px = float(np.hypot(*(np.asarray(p1) - np.asarray(p0)))) or 1.0
            len_nm = float(np.hypot((p1[0] - p0[0]) * self.px_y, (p1[1] - p0[1]) * self.px_x))
            k = len_nm / len_px
            it.update(arc=dist_px * k, heights=vals, widths=np.array([fwhm_px * k]),
                      length=len_nm, width=fwhm_px * k, height=rel_h,
                      height_max=float(np.nanmax(vals)))
            return
        cl = it["centerline"]
        diam_px = measure_diameter(img, cl, max_width=self.sp_maxw.value())
        heights = sample_along(img, cl)
        step = np.diff(cl, axis=0)
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(step[:, 0] * self.px_y, step[:, 1] * self.px_x))])
        widths = diam_px * self.px_mean
        stats = persistence_stats(cl, self.px_x, self.px_y)
        Lp = stats["Lp"]

        it.update(
            arc=arc,
            heights=heights,
            widths=widths,
            length=polyline_length(cl, self.px_x, self.px_y),
            width=float(np.nanmean(widths)) if np.any(np.isfinite(widths)) else np.nan,
            height=float(np.nanmean(heights)),
            height_max=float(np.nanmax(heights)),
            persistence_length=Lp,
            lp_min=stats["Lp_min"],
            lp_max=stats["Lp_max"],
            circularity=stats["circularity"],
            tortuosity=stats["tortuosity"],
            n_pixels=len(cl)
        )

    def _remeasure_all(self):
        for it in self.items:
            self._measure(it)
        self._refresh_table()

    def _selected_rows(self):
        return sorted({i.row() for i in self.table.selectedIndexes()})

    def _cut_selected(self):
        rows = [r for r in self._selected_rows() if self.items[r]["kind"] != "section"]
        if not rows:
            QMessageBox.information(self, "MoviTrack", "Select one or more polymers to cut.")
            return
        self._push_undo()
        for f in self._scope_frames():
            m = self.masks[f]
            for r in rows:
                m = cut_mask_along_centerline(m, self.items[r]["centerline"], width=2)
            self._set_masks(f, m)
        self._redraw()
        self.status_label.setText("Mask cut along selected centerlines")

    def _join_selected(self):
        rows = [r for r in self._selected_rows() if self.items[r]["kind"] != "section"]
        if len(rows) != 2:
            QMessageBox.information(self, "MoviTrack", "Select exactly two polymers to join.")
            return
        self._push_undo()
        c1, c2 = self.items[rows[0]]["centerline"], self.items[rows[1]]["centerline"]
        for f in self._scope_frames():
            self._set_masks(f, join_mask_endpoints(self.masks[f], c1, c2))
        self._redraw()
        self.status_label.setText("Polymers joined on mask")

    def _delete_selected(self):
        for r in reversed(self._selected_rows()):
            del self.items[r]
        self._refresh_table()
        self._redraw()

    # ------------------------------------------------------------
    #                     Mouse interaction
    # ------------------------------------------------------------
    def _on_press(self, ev):
        if ev.inaxes is not self.ax or ev.xdata is None or self.toolbar.mode:
            return
        y, x = float(ev.ydata), float(ev.xdata)
        if self.mode in ("paint", "erase"):
            self._push_undo()
            self._painting = True
            self._paint(y, x)
        elif self.mode == "path":
            if ev.button == 3 or ev.dblclick:
                self._finish_path()
                return
            self._pending.append((y, x))
            self._redraw()
        elif self.mode == "section":
            self._pending.append((y, x))
            if len(self._pending) == 2:
                self.items.append(self._new_item("section", p0=self._pending[0], p1=self._pending[1]))
                self._pending = []
                self._refresh_table()
            self._redraw()

    def _on_motion(self, ev):
        if self._painting and ev.inaxes is self.ax and ev.xdata is not None:
            self._paint(float(ev.ydata), float(ev.xdata))

    def _on_release(self, _ev):
        if self._painting:
            self._painting = False
            self._redraw()

    def _paint(self, y, x):
        rr, cc = draw_disk((y, x), self.sp_brush.value() + 0.5, shape=self.shape)
        sl = self._scope()
        self.masks[sl][:, rr, cc] = self.mode == "paint"
        self._counts[sl] = -1
        self._overlay.set_data(self._overlay_rgba())
        self._masked_im.set_data(self._masked_frame())
        self.canvas.draw_idle()

    def _finish_path(self):
        if len(self._pending) >= 2:
            self.items.append(self._new_polymer(self._pending, "manual"))
            self._refresh_table()
        self._pending = []
        self._redraw()

        def exp_decay(x, Lp):
            return np.exp(-x / Lp)

        try:
            popt, _ = curve_fit(exp_decay, s, C, p0=[50])
            return float(popt[0])
        except Exception:
            return np.nan

    # ------------------------------------------------------------
    #                          Drawing
    # ------------------------------------------------------------
    def _overlay_rgba(self):
        rgba = np.zeros(self.shape + (4,), dtype=float)
        rgba[self.mask] = (1.0, 0.0, 0.0, 0.35)
        return rgba

    def _masked_frame(self):
        return np.ma.array(self._display_img(), mask=~self.mask)

    def _palette(self):
        palette = COLOR_PALETTES[self.combo_color_palette.currentText()]
        ramp = np.arange(256, dtype=np.uint8).reshape(-1, 1)
        bgr = cv2.cvtColor(ramp, cv2.COLOR_GRAY2BGR) if palette is None else cv2.applyColorMap(ramp, palette)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).reshape(256, 3)
        cmap = ListedColormap(rgb / 255.0)
        cmap.set_bad("black")
        return cmap

    def _change_palette(self, *_):
        cmap = self._palette()
        self._frame_im.set_cmap(cmap)
        self._masked_im.set_cmap(cmap)
        self.canvas.draw_idle()

    def _redraw(self):
        ax, axm = self.ax, self.ax_masked
        if self._view is not None:
            self._view = (ax.get_xlim(), ax.get_ylim())
        ax.clear()
        axm.clear()
        lo, hi = self._vrange
        cmap = self._palette()
        self._frame_im = ax.imshow(self._display_img(), cmap=cmap, vmin=lo, vmax=hi)
        self._overlay = ax.imshow(self._overlay_rgba())
        self._masked_im = axm.imshow(self._masked_frame(), cmap=cmap, vmin=lo, vmax=hi)
        sel = set(self._selected_rows())
        for i, it in enumerate(self.items):
            if it["frame"] != self.frame:
                continue
            color = COLORS[i % len(COLORS)]
            lw = 3 if i in sel else 1.5
            if it["kind"] == "section":
                ax.plot([it["p0"][1], it["p1"][1]], [it["p0"][0], it["p1"][0]], "--", color=color, lw=lw)
                pos = it["p0"]
            else:
                cl = it["centerline"]
                ax.plot(cl[:, 1], cl[:, 0], "-", color=color, lw=lw)
                for b in it.get("branches", []):
                    ax.plot(b[:, 1], b[:, 0], "-", color=color, lw=lw)
                pos = cl[0]
            ax.text(pos[1], pos[0], str(i), color=color, fontsize=9, weight="bold")
        if self._pending:
            p = np.asarray(self._pending)
            ax.plot(p[:, 1], p[:, 0], "o-", color="cyan", ms=4)
        if self.msd_panel is not None:
            self.msd_panel.draw_tracks(ax, self.frame)
        flag = " (edited)" if self.frame in self.edited else ""
        ax.set_title(f"Frame {self.frame}: mask {int(self.mask.sum())} px{flag}", fontsize=9)
        axm.set_title(f"Frame {self.frame} with mask applied", fontsize=9)
        if self._view is not None:
            ax.set_xlim(self._view[0])
            ax.set_ylim(self._view[1])
        else:
            self._view = (ax.get_xlim(), ax.get_ylim())
        self.fig.tight_layout()
        self.canvas.draw_idle()
        self._update_bottom()

    def _fill_table(self, table, items):
        text, slot = table._button
        table.setRowCount(len(items))

        for r, it in enumerate(items):
            vals = [
                str(r),
                str(it["frame"]),
                it["kind"],
                f"{it['length']:.1f}",
                f"{it['width']:.2f}",
                f"{it['height']:.2f}",
                f"{it['height_max']:.2f}",
                f"{it.get('persistence_length', float('nan')):.1f}",
                f"{it.get('lp_min', float('nan')):.1f}",
                f"{it.get('lp_max', float('nan')):.1f}",
                f"{it.get('circularity', float('nan')):.3f}",
                f"{it.get('tortuosity', float('nan')):.2f}",
                str(it.get("n_pixels", "")),
                str(len(it.get("branches", []))) if it["kind"] != "section" else "",
            ]

            # Rellenar columnas de datos
            for c, v in enumerate(vals):
                table.setItem(r, c, QTableWidgetItem(v))

            # Botón en la última columna SIEMPRE
            last_col = table.columnCount() - 1
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, r=r: slot(r))
            table.setCellWidget(r, last_col, b)
            
    def _refresh_table(self):
        self._shown_item = None
        self._fill_table(self.table, self.items)
        self._fill_table(self.saved_table, self.saved)
        polys = [it for it in self.items if it["kind"] != "section"]
        if polys:
            self.summary_label.setText(
                f"{len(polys)} polymers — mean length {np.nanmean([p['length'] for p in polys]):.1f} {self.xy_unit}, "
                f"mean width {np.nanmean([p['width'] for p in polys]):.2f} {self.xy_unit}, "
                f"mean height {np.nanmean([p['height'] for p in polys]):.2f} {self.z_unit}")
        else:
            self.summary_label.setText("")
        self._update_bottom()

    def _save_item(self, row):
        it = self.items[row]
        if any(s["uid"] == it["uid"] for s in self.saved):
            self.status_label.setText("Profile already saved")
            return

        self.saved.append(dict(it))

        # Eliminar de la tabla superior
        self.items.pop(row)

        self._refresh_table()
        self.status_label.setText(f"Profile saved ({len(self.saved)} stored)")

    def _unsave_item(self, row):
        it = self.saved[row]
        # Opcional: devolverlo a la tabla superior
        self.items.append(it)
        del self.saved[row]
        self._refresh_table()
        self.status_label.setText("Profile removed")


    def _on_selection(self, source="measured"):
        table, items = ((self.saved_table, self.saved) if source == "saved"
                        else (self.table, self.items))
        rows = sorted({i.row() for i in table.selectedIndexes()})
        self._shown_item = (items[rows[0]], rows[0]) if rows else None
        if source == "measured":
            self._redraw()
        else:
            self._update_bottom()

    def _update_bottom(self):
        self.pfig.clear()
        if self._shown_item is None:
            self._plot_timeline()
        else:
            self._plot_profile(*self._shown_item)
        self.pfig.tight_layout()
        self.pcanvas.draw_idle()

    def _plot_profile(self, it, idx):
        ax = self.pfig.add_subplot(111)
        ax.plot(it["arc"], it["heights"], color=COLORS[idx % len(COLORS)])
        ax.set_xlabel(f"Distance ({self.xy_unit})")
        ax.set_ylabel(f"Height ({self.z_unit})")
        if it["kind"] == "section":
            ax.set_title(f"Cross-section (frame {it['frame']}): FWHM {it['width']:.2f} {self.xy_unit}, "
                         f"height {it['height']:.2f} {self.z_unit}", fontsize=9)
        else:
            ax.set_title(f"Polymer (frame {it['frame']})", fontsize=9)
            ax2 = ax.twinx()
            ax2.plot(it["arc"], it["widths"], color="gray", ls=":")
            ax2.set_ylabel(f"Width ({self.xy_unit})")

    def _plot_timeline(self):
        for f in np.where(self._counts < 0)[0]:
            self._counts[f] = ndi.label(self.masks[f])[1]
        area = self.masks.reshape(self.n_frames, -1).sum(axis=1) * self.px_x * self.px_y
        ax = self.pfig.add_subplot(111)
        ax.plot(area, color="red")
        ax.set_xlabel("Frame (click to jump)")
        ax.set_ylabel(f"Mask area ({self.xy_unit}²)", color="red")
        ax2 = ax.twinx()
        ax2.plot(self._counts, color="blue", ls=":")
        ax2.set_ylabel("Objects", color="blue")
        ax.axvline(self.frame, color="black", lw=1)

    def _on_timeline_click(self, ev):
        if self._shown_item is None and ev.inaxes is not None and ev.xdata is not None:
            self.slider.setValue(int(np.clip(round(ev.xdata), 0, self.n_frames - 1)))
    def _save_all_items(self):
        for it in self.items:
            if not any(s["uid"] == it["uid"] for s in self.saved):
                self.saved.append(dict(it))

        # Eliminar de la tabla superior los que ya están guardados
        self.items = [it for it in self.items if not any(s["uid"] == it["uid"] for s in self.saved)]

        self._refresh_table()
        self.status_label.setText(f"All profiles saved ({len(self.saved)} stored)")

    # ------------------------------------------------------------
    #                           Export
    # ------------------------------------------------------------
    def default_export_name(self, suffix, fallback):
        source_name = name_from_path(self.source_filename)
        return default_filename(source_name + suffix if source_name else fallback, suffix)

    def _export_csv(self):
        if not self.saved:
            QMessageBox.information(self, "MoviTrack", "No saved profiles to export (use >> to store them).")
            return
        path = save_dialog(
            self, "movitrack_profiles", "Save profile summary",
            self.default_export_name("_profiles.csv", "profiles.csv"), "CSV Files (*.csv)")[0]
        if not path:
            return
        if not path.lower().endswith(".csv"):
            path += ".csv"
        stem = os.path.splitext(path)[0]
        points_path = stem + "_points.csv"

        def num(v, nd=4):
            return "" if v is None or not np.isfinite(v) else f"{float(v):.{nd}f}"

        summary_hdr = ["id", "frame", "type",
                f"length_{self.xy_unit}",
                f"width_mean_{self.xy_unit}",
                f"width_std_{self.xy_unit}",
                f"height_mean_{self.z_unit}",
                f"height_max_{self.z_unit}",
                "n_pixels",
                f"persistence_length_{self.xy_unit}",
                f"persistence_length_min_{self.xy_unit}",
                f"persistence_length_max_{self.xy_unit}",
                "circularity", "tortuosity", "n_branches"]
        points_hdr = ["id", "frame", "type", f"distance_{self.xy_unit}",
                      f"height_{self.z_unit}", f"width_{self.xy_unit}"]
        nan = float("nan")

        try:
            with open(path, "w", newline="") as fs, open(points_path, "w", newline="") as fp:
                ws, wp = csv.writer(fs), csv.writer(fp)
                ws.writerow(summary_hdr)
                wp.writerow(points_hdr)
                for i, it in enumerate(self.saved):
                    finite = np.any(np.isfinite(it["widths"]))
                    ws.writerow([
                        i, it["frame"], it["kind"],
                        num(it["length"]), num(it["width"]),
                        num(np.nanstd(it["widths"])) if finite else "",
                        num(it["height"]), num(it["height_max"]),
                        it.get("n_pixels", ""),
                        num(it.get("persistence_length", nan)),
                        num(it.get("lp_min", nan)), num(it.get("lp_max", nan)),
                        num(it.get("circularity", nan)), num(it.get("tortuosity", nan)),
                        len(it.get("branches", [])) if it["kind"] != "section" else "",
                    ])
                    widths = it["widths"] if it["kind"] != "section" else [None] * len(it["arc"])
                    for a, h, wd in zip(it["arc"], it["heights"], widths):
                        wp.writerow([i, it["frame"], it["kind"], num(a), num(h), num(wd)])
        except OSError as exc:
            QMessageBox.warning(self, "MoviTrack", f"Could not save {path}:\n{exc}")
            return
        self.status_label.setText(f"Saved {os.path.basename(path)} and {os.path.basename(points_path)}")

    def _change_units(self):
        mode = self.cb_units.currentText()
        if mode == "px":
            self.xy_unit = "px"
            self.px_x = 1.0
            self.px_y = 1.0
        else:
            # restore calibrated values
            self.xy_unit = "nm"
            # px_x_nm and px_y_nm were stored in __init__
            self.px_x = float(self.px_x_nm)
            self.px_y = float(self.px_y_nm)

        self._remeasure_all()
        self._refresh_table()
        self._redraw()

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
        lo, hi = _display_range(image)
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
