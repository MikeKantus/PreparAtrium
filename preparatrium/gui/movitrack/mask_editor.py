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
from preparatrium.gui.movitrack.msd_panel import MsdPanel
from preparatrium.core.session import default_filename, name_from_path
from preparatrium.gui.widgets.file_dialogs import save_dialog
from preparatrium.core.annotations import COLOR_PALETTES
from preparatrium.core.movitrack.particle_vectors import SkeletonDetectionParams


from preparatrium.core.movitrack.frames import display_range
from preparatrium.core.polymers.measurements import measure_item
from preparatrium.core.movitrack.export import write_profile_csvs
from preparatrium.gui.movitrack.editor_constants import COLORS, MAX_UNDO, SCOPES
from preparatrium.gui.movitrack.roi_picker import RoiPickerDialog
from preparatrium.gui.movitrack.editor_frames import EditorFramesMixin
from preparatrium.gui.movitrack.editor_segmentation import EditorSegmentationMixin
from preparatrium.gui.movitrack.editor_polymers import EditorPolymersMixin
from preparatrium.gui.movitrack.editor_drawing import EditorDrawingMixin
from preparatrium.gui.movitrack.editor_results import EditorResultsMixin
from preparatrium.gui.movitrack.editor_layout import EditorLayoutMixin


class MaskEditorDialog(
    EditorFramesMixin,
    EditorSegmentationMixin,
    EditorPolymersMixin,
    EditorDrawingMixin,
    EditorResultsMixin,
    EditorLayoutMixin,
    QDialog,
):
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
        self._vrange = display_range(self.height_stack[::max(1, self.n_frames // 10)])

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

        seg, seg_btns = self._build_segmentation_box()

        temporal = self._build_temporal_box()

        params = self._build_params_box()
        modes = self._build_mode_box()

        actions = self._build_actions_box()

        left_w = self._build_left_column(actions, modes, params, seg, seg_btns, temporal)

        slider_row = self._build_viewer()

        center_w = self._build_bottom_canvas(slider_row)

        tabs = self._build_results()

        self._build_root(center_w, left_w, tabs)













































            












