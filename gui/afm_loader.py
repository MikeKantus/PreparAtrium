# gui/afm_loader.py
# (This file is the corrected version: histogram in a separate panel and without "Open Drift Panel")

import os
import io
import json
import time
import re
import numpy as np
import cv2
import matplotlib.pyplot as plt
import h5py
import tifffile
from PySide6.QtWidgets import (
    QTableWidgetItem, QWidget, QLabel, QPushButton, QVBoxLayout, QHBoxLayout, QListWidget,
    QFileDialog, QComboBox, QSlider, QProgressBar, QApplication,
    QSpinBox, QSizePolicy, QCheckBox, QListWidgetItem, QFrame, QGridLayout,
    QToolButton, QSplitter, QGroupBox, QLineEdit, QDoubleSpinBox, QListView, 
    QTableWidget, QHeaderView, QAbstractItemView, QDialog, QDialogButtonBox,
    QFormLayout, QMessageBox
)
import warnings
from scipy.interpolate import Rbf, RBFInterpolator
from scipy.ndimage import (
            gaussian_filter,
            median_filter,
            binary_opening,
            binary_closing,
            binary_dilation,
            binary_erosion
        )
from scipy.interpolate import UnivariateSpline
from PySide6.QtGui import QPixmap, QImage, QIcon, QFont
from AFMReader.asd import load_asd
from gui.movitrack_window import MoviTrackWindow
from AFMReader.spm import load_spm
from PySide6.QtCore import Qt, QTimer, QSize, QEvent
from core.ui_utils import WrappedLabel, frame_to_qimage_safe
from gui.styles.app_theme import section_title
from core.preloader_hsafm import preload_hsafm_folder
from core.afm_filters import (
    smooth_filter, despike_outliers, line_level, median_filter, plane_fit_subtract, smooth_filter,
)
from core.video_annotations import annotate_frame, get_display_range, COLOR_PALETTES
from core.afm_filters import remove_lines
from core.masked_flatten import masked_flatten, masked_fft_clean, ROW_METHODS


# afmlevel integration for advanced leveling/flattening
try:
    from afmlevel.background_model import xyplanefit, linefit, subtract_median, level_ml_bg
    from afmlevel.mask_model import apply_level, ml_mask, apply_level_weighted, ml_edges, level_ml_mask
    from afmlevel.mask_model import dilation, erosion, remove_small_holes, remove_small_objects, remove_small_zeros, swap01, disk
    AFMLEVEL_AVAILABLE = True
except ImportError:
    AFMLEVEL_AVAILABLE = False
    print("Note: afmlevel not available. Using fallback masked_flatten.")

# Hugging Face Hub integration for ML models
try:
    import huggingface_hub
    HF_HUB_AVAILABLE = True
except ImportError:
    HF_HUB_AVAILABLE = False
except ImportError:
    AFMLEVEL_AVAILABLE = False
    print("Note: afmlevel not available. Using fallback masked_flatten.")
from core.session_name import get_session_name, set_session_name, default_filename, name_from_path, save_dialog, open_dialog, open_files_dialog, folder_dialog

from playnano.processing.filters import (
    remove_plane,
    row_median_align,
    zero_mean,
    polynomial_flatten,
    gaussian_filter,
    vertical_flip,
)

try:
    from playnano.io.loader import load_afm_stack
    HAS_PLAYNANO = True
except Exception as e:
    HAS_PLAYNANO = False
    print("DEBUG: PlayNano CANNOT be imported", e)

def numpy_to_qimage(frame):
    if frame is None:
        return QImage()
    arr = np.asarray(frame)
    if arr.ndim != 2:
        raise ValueError("Frame must be 2D")
    if arr.dtype != np.uint8:
        f = arr.astype(np.float32)
        f = f - np.nanmin(f)
        rng = np.nanmax(f)
        if rng == 0:
            rng = 1.0
        f = (f / rng * 255.0).astype(np.uint8)
        arr = f
    h, w = arr.shape
    bytes_per_line = w
    return QImage(arr.data, w, h, bytes_per_line, QImage.Format_Grayscale8)


def _natural_path_key(path):
    """Sort frame files consistently, including numeric portions of their names."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", os.path.basename(path))]

def _persist_z_scale_metadata(metadata, frames, json_path):
    """Add physical Z limits from converted frames and persist them in the sidecar JSON."""
    values = np.asarray(frames, dtype=float)
    values = values[np.isfinite(values)]
    if values.size:
        metadata["z_scale_min_nm"] = float(np.min(values))
        metadata["z_scale_max_nm"] = float(np.max(values))
    with open(json_path, "w", encoding="utf-8") as metadata_file:
        json.dump(metadata, metadata_file, indent=2)
    return metadata


def _zero_baseline_per_frame(frames):
    """Shift each finite frame independently so its minimum height is zero."""
    normalized = np.asarray(frames, dtype=np.float32).copy()
    for frame in normalized:
        finite = np.isfinite(frame)
        if finite.any():
            frame[finite] -= np.min(frame[finite])
    return normalized


def _zero_asd_z_offset(frames, metadata):
    """Remove one ASD stack-wide Z offset and record its actual height range."""
    normalized = np.asarray(frames, dtype=np.float32).copy()
    finite = np.isfinite(normalized)
    if finite.any():
        z_min = float(np.min(normalized[finite]))
        z_max = float(np.max(normalized[finite]))
        normalized[finite] -= z_min
        height_range = z_max - z_min
    else:
        z_min = height_range = 0.0
    metadata.update({
        "_source_format": "asd",
        "asd_z_offset_corrected": True,
        "asd_z_offset_nm": z_min,
        "z_scale_min_nm": 0.0,
        "z_scale_max_nm": height_range,
        "z_display_min_nm": 0.0,
        "z_display_max_nm": height_range,
        "z_max_height_nm": height_range,
    })
    return normalized, metadata


def _find_asd_cache(path):
    """Find an ASD sidecar JSON and its existing frame TIFFs without reading image data."""
    base = os.path.splitext(path)[0]
    json_path = base + ".json"
    if not os.path.isfile(json_path):
        return None
    prefix = os.path.basename(base) + "_frame"
    folder = os.path.dirname(path)
    tif_paths = sorted(
        (os.path.join(folder, name) for name in os.listdir(folder)
         if name.startswith(prefix) and name.lower().endswith(".tif")),
        key=_natural_path_key,
    )
    if not tif_paths:
        return None
    with open(json_path, "r", encoding="utf-8") as f:
        metadata = dict(json.load(f))
    metadata["_source_format"] = "asd"
    return metadata, tif_paths


def _read_asd_cache(path):
    """Return cached ASD frames and metadata when a JSON and any matching TIFF exist."""
    cache = _find_asd_cache(path)
    if cache is None:
        return None
    metadata, tif_paths = cache
    frames = [np.asarray(tifffile.imread(tif_path), dtype=np.float32) for tif_path in tif_paths]
    stack = np.stack(frames, axis=0)
    return stack, metadata, tif_paths


def _load_and_cache_asd(path):
    """Load an ASD file, remove its stack-wide Z offset, and refresh its TIFF cache."""
    result = load_asd(path, channel="TP")
    frames = result[0]
    metadata = dict(result[2] or {})
    frames, metadata = _zero_asd_z_offset(frames, metadata)
    if "x_range_nm" not in metadata and "x_nm" in metadata:
        metadata["x_range_nm"] = float(metadata["x_nm"])
    if "y_range_nm" not in metadata and "y_nm" in metadata:
        metadata["y_range_nm"] = float(metadata["y_nm"])
    if "pixel_size_nm" not in metadata and "x_range_nm" in metadata and metadata.get("x_pixels"):
        metadata["pixel_size_nm"] = metadata["x_range_nm"] / metadata["x_pixels"]
    if "real_fps" not in metadata and metadata.get("frame_time"):
        metadata["real_fps"] = 1000.0 / metadata["frame_time"]
    metadata.setdefault("channel1", "TP")

    # Flip ASD images vertically as they come reversed in Y axis (like JPK)
    frames = np.flip(frames, axis=1)

    base = os.path.splitext(path)[0]
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    if frames.ndim == 2:
        frames = frames[np.newaxis, ...]
    tif_paths = []
    for i, frame in enumerate(frames):
        tif_path = f"{base}_frame{i:04d}.tif"
        tifffile.imwrite(tif_path, frame.astype(np.float32))
        tif_paths.append(tif_path)
    return tif_paths, metadata
    
def normalize_meta_with_aliases(meta, aliases):
    normalized = {}
    for key, alias_list in aliases.items():
        for alias in alias_list:
            if alias in meta:
                normalized[key] = meta[alias]
                break
    return normalized

class AFMLoaderWidget(QWidget):
    # Any new preview (filters, accept, reload...) drops the live object mask
    @property
    def processed_stack(self):
        return self._processed_stack

    @processed_stack.setter
    def processed_stack(self, value):
        self._processed_stack = value
        self._pending_history = []

    def __init__(self, main_window=None):
        super().__init__()
        self.main_window = main_window

        # --- Window ---
        self.resize(1680, 1050)
        self.setMinimumWidth(200)

        # --- Internal state ---
        self.speed_multiplier = 1.0
        self.original_stack = None
        self.current_stack = None
        self.processed_stack = None
        self.meta = {}
        self._load_settings()
        if not isinstance(self.meta.get("processing_templates"), dict):
            self.meta["processing_templates"] = {}
        self.current_file_or_folder = os.getcwd()
        self.current_frame = 0
        self.thumbnail_cache = {}
        # Metadata equivalences between formats
        self.meta_aliases = {
            "num_imgs": ["num_imgs", "n_frames", "frames", "frame_count"],
            "pixel_size_nm": ["pixel_size_nm", "px_size_nm", "nm_per_pixel", "pixel_nm"],
            "x_range_nm": ["x_range_nm", "scan_size_x_nm", "range_x_nm", "x_nm"],
            "y_range_nm": ["y_range_nm", "scan_size_y_nm", "range_y_nm", "y_nm"],
            "frame_rate": ["frame_rate", "line_rate_hz", "scan_rate_hz"],
            "real_fps": ["FPS", "real_fps", "fps"],
            "x_pixels": ["x_pixels", "x_num_pix", "width_px"],
            "y_pixels": ["y_pixels", "y_num_pix", "height_px"],
            "channel": ["channel", "mode", "signal"]
        }

        # --- Fonts ---
        self.btn_font = QFont()
        self.btn_font.setPointSize(10)

        # ============================================================
        #  A1 + A2 — FOLDERS AND FILES EXPLORER
        # ============================================================

        # Top bar
        self.combo_parent_files = QComboBox()
        font_small = QFont()
        font_small.setPointSize(8)
        self.combo_parent_files.setFont(font_small)
        self.combo_parent_files.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.combo_parent_files.setMinimumContentsLength(20)
        self.combo_parent_files.setMaximumWidth(300)

        self.btn_refresh_files = QToolButton()
        self.btn_refresh_files.setText("Refresh")
        self.btn_up = QPushButton("Up")
        self.btn_open_in_explorer = QToolButton()
        self.btn_open_in_explorer.setText("Open folder")

        top_bar = QHBoxLayout()
        top_buttonsOpen = QHBoxLayout()
        top_buttonsOpen.addWidget(self.combo_parent_files)
        
        top_folders = QHBoxLayout() 
        top_folders.addWidget(self.btn_open_in_explorer)
        top_folders.addWidget(self.btn_refresh_files)
        top_folders.addWidget(self.btn_up)
        

        # Session name (default prefix for every saved file)
        self.edit_session_name = QLineEdit()
        self.edit_session_name.setPlaceholderText("Name used as prefix when saving files")
        self.edit_session_name.textEdited.connect(set_session_name)

        # Folder preview (A1)
        self.list_file_preview = QListWidget()
        self.list_file_preview.setViewMode(QListWidget.IconMode)
        self.list_file_preview.setIconSize(QSize(64, 48))
        self.list_file_preview.setMaximumHeight(350)
        self.list_file_preview.setSizePolicy(QSizePolicy.MinimumExpanding, QSizePolicy.Expanding)
        self.list_file_preview.setMinimumWidth(150)

        self.list_file_preview.setWrapping(True)
        self.list_file_preview.setFlow(QListView.LeftToRight)
        self.list_file_preview.setResizeMode(QListWidget.Adjust)
        self.list_file_preview.setMovement(QListWidget.Static)
        self.list_file_preview.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list_file_preview.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.list_file_preview.setGridSize(QSize(75,75))  # ← Controls how many items fit per row
        self.list_file_preview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        
        # File list (A2)
        self.list_files = QListWidget()
        self.list_files.setIconSize(QSize(48, 48))
        self.list_files.setSelectionMode(QListWidget.ExtendedSelection)
        self.list_files.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        # Allow mixed sizes (A2)
        self.chk_allow_mixed_sizes = QCheckBox("Allow mixed images")
        self.chk_allow_mixed_sizes.setChecked(False)


        # ============================================================
        #  ADVANCED LEVELING (GROUP 1) - using afmlevel
        # ============================================================

        self.group_advanced_level = QGroupBox("Advanced Leveling (afmlevel)")
        layout_advL = QVBoxLayout()
        self.group_advanced_level.setStyleSheet("QGroupBox { margin-top: 4px; }")
        layout_advL.setContentsMargins(4, 4, 4, 4)
        layout_advL.setSpacing(4)
        
        # Row 1: Simple leveling dropdowns
        simple_row = QHBoxLayout()
        simple_row.addWidget(QLabel("Simple leveling"))
        
        # Old simple leveling options (None, Plane, Line)
        self.combo_simple_leveling = QComboBox()
        self.combo_simple_leveling.addItems(["None", "Plane", "Line"])
        self.combo_simple_leveling.setCurrentIndex(0)
        simple_row.addWidget(self.combo_simple_leveling)
        simple_row.addStretch()
        layout_advL.addLayout(simple_row)
        
        # Row 2: Checkbox to enable advanced leveling options
        self.chk_use_advanced_leveling = QCheckBox("Use advanced leveling options")
        self.chk_use_advanced_leveling.setChecked(False)
        layout_advL.addWidget(self.chk_use_advanced_leveling)
        
        # Row 3: Method, Poly X and Poly Y in same row
        params_row = QHBoxLayout()
        params_row.addWidget(QLabel("Method:"))
        self.combo_level_method = QComboBox()
        self.combo_level_method.addItems([
            "plane", "line", "med_line", "mean_plane", "log_y"
        ])
        self.combo_level_method.setCurrentText("plane")
        self.combo_level_method.setToolTip("Leveling method: plane (2D poly), line (row-wise), med_line (median row-wise), mean_plane, log_y")
        params_row.addWidget(self.combo_level_method)
        
        params_row.addWidget(QLabel("Poly X order:"))
        self.spin_afmlevel_polyx = QSpinBox()
        self.spin_afmlevel_polyx.setRange(0, 6)
        self.spin_afmlevel_polyx.setValue(1)
        self.spin_afmlevel_polyx.setFixedWidth(55)
        params_row.addWidget(self.spin_afmlevel_polyx)
        
        params_row.addWidget(QLabel("Poly Y order:"))
        self.spin_afmlevel_polyy = QSpinBox()
        self.spin_afmlevel_polyy.setRange(0, 6)
        self.spin_afmlevel_polyy.setValue(1)
        self.spin_afmlevel_polyy.setFixedWidth(55)
        params_row.addWidget(self.spin_afmlevel_polyy)
        layout_advL.addLayout(params_row)
        
        # Row 4: Zero median checkbox
        zero_median_row = QHBoxLayout()
        self.chk_zero_median = QCheckBox("Zero median after leveling")
        self.chk_zero_median.setChecked(True)
        self.chk_zero_median.setToolTip("Subtract the median value to ensure zero-height reference")
        zero_median_row.addWidget(self.chk_zero_median)
        zero_median_row.addStretch()
        layout_advL.addLayout(zero_median_row)
        
        # Row 5: ML Leveling (level_ml_mask) section
        ml_leveling_row = QHBoxLayout()
        self.chk_use_ml_leveling = QCheckBox("Use ML leveling (level_ml_mask)")
        self.chk_use_ml_leveling.setChecked(False)
        self.chk_use_ml_leveling.setToolTip("Use ML model for advanced leveling with automatic feature detection")
        ml_leveling_row.addWidget(self.chk_use_ml_leveling)
        
        ml_leveling_row.addWidget(QLabel("Method:"))
        self.combo_ml_leveling_method = QComboBox()
        self.combo_ml_leveling_method.addItems([
            "iterative-ml-mask",
            "ml-mask",
            "multi-plane-ml-mask",
            "ml-edge-mask",
            "multi-plane-ml-mask-line"
        ])
        self.combo_ml_leveling_method.setCurrentText("iterative-ml-mask")
        self.combo_ml_leveling_method.setFixedWidth(180)
        self.combo_ml_leveling_method.setToolTip("ML leveling routine: iterative-ml-mask (recommended), ml-mask (faster), multi-plane-ml-mask (multi-level)")
        ml_leveling_row.addWidget(self.combo_ml_leveling_method)
        
        ml_leveling_row.addWidget(QLabel("Threshold:"))
        self.spin_ml_leveling_threshold = QDoubleSpinBox()
        self.spin_ml_leveling_threshold.setRange(0.0, 1.0)
        self.spin_ml_leveling_threshold.setValue(0.5)
        self.spin_ml_leveling_threshold.setSingleStep(0.05)
        self.spin_ml_leveling_threshold.setFixedWidth(60)
        self.spin_ml_leveling_threshold.setToolTip("Sigmoid threshold for ML mask binarization")
        ml_leveling_row.addWidget(self.spin_ml_leveling_threshold)
        
        ml_leveling_row.addWidget(QLabel("Min size:"))
        self.spin_ml_leveling_min_size = QSpinBox()
        self.spin_ml_leveling_min_size.setRange(1, 1000)
        self.spin_ml_leveling_min_size.setValue(30)
        self.spin_ml_leveling_min_size.setFixedWidth(55)
        self.spin_ml_leveling_min_size.setToolTip("Minimum feature size to preserve")
        ml_leveling_row.addWidget(self.spin_ml_leveling_min_size)
        
        ml_leveling_row.addWidget(QLabel("Device:"))
        self.combo_ml_leveling_device = QComboBox()
        self.combo_ml_leveling_device.addItems(["auto", "cpu", "cuda"])
        self.combo_ml_leveling_device.setCurrentText("auto")
        self.combo_ml_leveling_device.setFixedWidth(70)
        self.combo_ml_leveling_device.setToolTip("Compute device for ML model")
        ml_leveling_row.addWidget(self.combo_ml_leveling_device)
        
        layout_advL.addLayout(ml_leveling_row)
        
        # Apply button row
        bottom_row = QHBoxLayout()
        bottom_row.addStretch()
        
        self.btn_apply_leveling = QPushButton("Apply advanced leveling")
        self.btn_apply_leveling.clicked.connect(lambda: self.apply_advanced_pipeline(self.current_stack))
        bottom_row.addWidget(self.btn_apply_leveling)
        
        layout_advL.addLayout(bottom_row)
        
        self.group_advanced_level.setLayout(layout_advL)


        # ============================================================
        #  ADVANCED SMOOTHING AND DENOISING (GROUP 2)
        # ============================================================

        self.group_advanced_smooth = QGroupBox("Advanced Smoothing and Denoising")
        layout_SD = QVBoxLayout()
        self.group_advanced_smooth.setStyleSheet("QGroupBox { margin-top: 4px; }")
        layout_SD.setContentsMargins(4, 4, 4, 4)
        layout_SD.setSpacing(4)
        
        # Smooth method + parameters in one row
        smooth_row = QHBoxLayout()
        
        smooth_row.addWidget(QLabel("Smooth"))
        self.combo_smooth = QComboBox()
        self.combo_smooth.addItems([
            "None", "Median filter", "Gaussian smooth", "Kernel (mean) smooth"
        ])
        self.combo_smooth.currentTextChanged.connect(self._update_smooth_controls)
        smooth_row.addWidget(self.combo_smooth)

        smooth_row.addWidget(QLabel("Sigma / Kernel size"))
        self.spin_smooth_sigma = QDoubleSpinBox()
        self.spin_smooth_sigma.setRange(0.1, 10.0)
        self.spin_smooth_sigma.setFixedWidth(65)
        smooth_row.addWidget(self.spin_smooth_sigma)

        # For Median filter: use spin_median_size (renamed for reuse)
        # For Gaussian: spin_smooth_sigma
        # For Kernel: spin_smooth_size (reusing spin_smooth_sigma for all)
        
        smooth_row.addStretch()
        layout_SD.addLayout(smooth_row)

        # Despike
        despike_row = QHBoxLayout()

        self.chk_despike = QCheckBox("Remove spikes")
        despike_row.addWidget(self.chk_despike)

        despike_row.addWidget(QLabel("Sigma"))
        self.spin_despike_sigma = QSpinBox()
        self.spin_despike_sigma.setRange(1, 10)
        self.spin_despike_sigma.setFixedWidth(55)
        despike_row.addWidget(self.spin_despike_sigma)

        despike_row.addWidget(QLabel("Radius"))
        self.spin_despike_neighborhood = QSpinBox()
        self.spin_despike_neighborhood.setRange(1, 7)
        self.spin_despike_neighborhood.setFixedWidth(55)
        despike_row.addWidget(self.spin_despike_neighborhood)

        layout_SD.addLayout(despike_row)

        # Remove lines: pick two points on the preview, bad scan lines between
        # them are replaced by the interpolation of the neighbouring lines.
        self._line_points = []
        self._preview_layout = {}
        lines_row = QHBoxLayout()
        self.btn_pick_lines = QPushButton("Remove lines: pick 2 points")
        self.btn_pick_lines.setCheckable(True)
        self.btn_pick_lines.toggled.connect(self._on_pick_lines_toggled)
        lines_row.addWidget(self.btn_pick_lines)
        self.chk_lines_all_frames = QCheckBox("All frames")
        lines_row.addWidget(self.chk_lines_all_frames)
        self.btn_apply_lines = QPushButton("Undo")
        self.btn_apply_lines.setToolTip("Undo the last Remove lines (right-click on the preview to pick/remove)")
        self.btn_apply_lines.clicked.connect(self._undo_remove_lines)
        self._lines_undo = []
        lines_row.addWidget(self.btn_apply_lines)
        layout_SD.addLayout(lines_row)

        # Apply button for smoothing and denoising
        self.btn_apply_smoothing = QPushButton("Apply smoothing and denoising")
        self.btn_apply_smoothing.clicked.connect(lambda: self.apply_smoothing_pipeline(self.current_stack))
        layout_SD.addWidget(self.btn_apply_smoothing)

        self.group_advanced_smooth.setLayout(layout_SD)
       
        # ============================================================
        #  ADVANCED FLATTENING PANEL (afmlevel-based)
        # ============================================================

        self.group_advanced_flat = QGroupBox("Advanced Flattening (afmlevel ML)")
        layout_advF = QVBoxLayout()
        self.group_advanced_flat.setStyleSheet("QGroupBox { margin-top: 4px; }")
        layout_advF.setContentsMargins(4, 4, 4, 4)
        layout_advF.setSpacing(4)

        # Simple flatten and ML Background in same row
        flatten_row = QHBoxLayout()
        flatten_row.addWidget(QLabel("Simple flatten"))
        self.combo_simple_flatten = QComboBox()
        self.combo_simple_flatten.addItems(["None", "Histogram", "Polynomial"])
        self.combo_simple_flatten.setCurrentIndex(0)
        flatten_row.addWidget(self.combo_simple_flatten)
        
        flatten_row.addWidget(QLabel("Model:"))
        self.combo_flatten_model = QComboBox()
        self.combo_flatten_model.addItems(["bg-unet", "mask-unet", "edge-unet"])
        self.combo_flatten_model.setCurrentText("bg-unet")
        self.combo_flatten_model.setFixedWidth(100)
        self.combo_flatten_model.setToolTip("ML model for flattening: bg-unet (background), mask-unet (mask), edge-unet (edges)")
        flatten_row.addWidget(self.combo_flatten_model)
        
        self.chk_use_ml_background = QCheckBox("Use ML background")
        self.chk_use_ml_background.setChecked(False)
        self.chk_use_ml_background.setToolTip("Use machine learning model to predict and subtract background")
        flatten_row.addWidget(self.chk_use_ml_background)
        
        flatten_row.addStretch()
        layout_advF.addLayout(flatten_row)
        
        # ML Background parameters row
        ml_bg_row = QHBoxLayout()
        ml_bg_row.addWidget(QLabel("Line order:"))
        self.spin_ml_bg_line_order = QSpinBox()
        self.spin_ml_bg_line_order.setRange(0, 6)
        self.spin_ml_bg_line_order.setValue(3)
        self.spin_ml_bg_line_order.setFixedWidth(55)
        self.spin_ml_bg_line_order.setToolTip("Polynomial order for final line-based correction")
        ml_bg_row.addWidget(self.spin_ml_bg_line_order)
        
        ml_bg_row.addWidget(QLabel("Device:"))
        self.combo_ml_device = QComboBox()
        self.combo_ml_device.addItems(["auto", "cpu", "cuda"])
        self.combo_ml_device.setCurrentText("auto")
        self.combo_ml_device.setFixedWidth(70)
        self.combo_ml_device.setToolTip("Compute device for ML model")
        ml_bg_row.addWidget(self.combo_ml_device)
        ml_bg_row.addStretch()
        layout_advF.addLayout(ml_bg_row)
        
        # ML Mask for feature detection (ml_mask)
        ml_mask_row = QHBoxLayout()
        self.chk_use_ml_mask = QCheckBox("Generate ML mask")
        self.chk_use_ml_mask.setChecked(False)
        self.chk_use_ml_mask.setToolTip("Generate mask using ML model (1=background, 0=feature)")
        self.chk_use_ml_mask.stateChanged.connect(self._apply_advanced_flatten)
        ml_mask_row.addWidget(self.chk_use_ml_mask)
        
        ml_mask_row.addWidget(QLabel("Threshold:"))
        self.spin_ml_mask_threshold = QDoubleSpinBox()
        self.spin_ml_mask_threshold.setRange(0.0, 1.0)
        self.spin_ml_mask_threshold.setValue(0.5)
        self.spin_ml_mask_threshold.setSingleStep(0.1)
        self.spin_ml_mask_threshold.setFixedWidth(60)
        self.spin_ml_mask_threshold.setToolTip("Sigmoid threshold for mask prediction")
        self.spin_ml_mask_threshold.valueChanged.connect(self._apply_advanced_flatten)
        ml_mask_row.addWidget(self.spin_ml_mask_threshold)
        
        ml_mask_row.addWidget(QLabel("Min size:"))
        self.spin_ml_mask_min_size = QSpinBox()
        self.spin_ml_mask_min_size.setRange(1, 100)
        self.spin_ml_mask_min_size.setValue(30)
        self.spin_ml_mask_min_size.setFixedWidth(55)
        self.spin_ml_mask_min_size.setToolTip("Minimum zero-region size to preserve")
        self.spin_ml_mask_min_size.valueChanged.connect(self._apply_advanced_flatten)
        ml_mask_row.addWidget(self.spin_ml_mask_min_size)
        
        # Show mask checkbox for live preview
        self.chk_show_ml_mask = QCheckBox("Show mask")
        self.chk_show_ml_mask.setChecked(False)
        self.chk_show_ml_mask.setToolTip("Show the generated ML mask for threshold adjustment")
        self.chk_show_ml_mask.stateChanged.connect(self._update_mask_preview)
        ml_mask_row.addWidget(self.chk_show_ml_mask)
        
        ml_mask_row.addStretch()
        layout_advF.addLayout(ml_mask_row)
        
        # Zero median option (applies to both ML methods)
        zero_median_row = QHBoxLayout()
        self.chk_zero_median_flatten = QCheckBox("Zero median after flattening")
        self.chk_zero_median_flatten.setChecked(True)
        self.chk_zero_median_flatten.setToolTip("Subtract the median value to ensure zero-height reference")
        zero_median_row.addWidget(self.chk_zero_median_flatten)
        zero_median_row.addStretch()
        layout_advF.addLayout(zero_median_row)
        
        # Buttons
        self.btn_apply_adv_flat = QPushButton("Apply advanced flatten (ML)")
        self.btn_apply_adv_flat.clicked.connect(self._apply_advanced_flatten)

        self.btn_apply_fft = QPushButton("Apply FFT artifact removal")
        self.btn_apply_fft.clicked.connect(self._apply_fft_clean)
        
        buttons_row = QHBoxLayout()
        buttons_row.addWidget(self.btn_apply_fft)
        buttons_row.addWidget(self.btn_apply_adv_flat)
        
        # FFT grow parameter
        buttons_row.addWidget(QLabel("FFT grow:"))
        self.spin_flat_grow = QSpinBox()
        self.spin_flat_grow.setRange(0, 20)
        self.spin_flat_grow.setValue(3)
        self.spin_flat_grow.setFixedWidth(55)
        self.spin_flat_grow.setToolTip("Grow radius for FFT artifact removal")
        buttons_row.addWidget(self.spin_flat_grow)
        
        # Add all widgets to panel
        layout_advF.addLayout(buttons_row)

        self.group_advanced_flat.setLayout(layout_advF)

        # ============================================================
        #  ML TOOLS GROUP
        # ============================================================
        self.group_ml_tools = QGroupBox("ML Tools (afmlevel)")
        layout_ML = QVBoxLayout()
        self.group_ml_tools.setStyleSheet("QGroupBox { margin-top: 4px; }")
        layout_ML.setContentsMargins(4, 4, 4, 4)
        layout_ML.setSpacing(4)
        
        # Hugging Face token configuration (to suppress rate limit warning)
        hf_token_row = QHBoxLayout()
        hf_token_row.addWidget(QLabel("HF Token:"))
        self.input_hf_token = QLineEdit()
        self.input_hf_token.setPlaceholderText("Set Hugging Face token for higher rate limits...")
        self.input_hf_token.setFixedWidth(250)
        self.input_hf_token.setToolTip("Enter your Hugging Face token from https://huggingface.co/settings/tokens")
        self.input_hf_token.editingFinished.connect(self._set_hf_token)
        hf_token_row.addWidget(self.input_hf_token)
        
        # Load saved token if exists
        saved_token = self.meta.get("hf_token", "")
        if saved_token:
            self.input_hf_token.setText(saved_token)
            self._set_hf_token()
        
        hf_token_row.addStretch()
        layout_ML.addLayout(hf_token_row)
        
        # ML Edges detection
        edges_row = QHBoxLayout()
        self.chk_use_ml_edges = QCheckBox("Detect edges (ML)")
        self.chk_use_ml_edges.setChecked(False)
        self.chk_use_ml_edges.setToolTip("Detect edges using ML model")
        self.chk_use_ml_edges.stateChanged.connect(lambda: self._apply_ml_edges() if self.chk_use_ml_edges.isChecked() else None)
        edges_row.addWidget(self.chk_use_ml_edges)
        
        edges_row.addWidget(QLabel("Device:"))
        self.combo_ml_edges_device = QComboBox()
        self.combo_ml_edges_device.addItems(["auto", "cpu", "cuda"])
        self.combo_ml_edges_device.setCurrentText("auto")
        self.combo_ml_edges_device.setFixedWidth(70)
        edges_row.addWidget(self.combo_ml_edges_device)
        edges_row.addStretch()
        layout_ML.addLayout(edges_row)
        
        # Mask operations (morphological)
        morph_row = QHBoxLayout()
        self.btn_dilation = QPushButton("Dilation")
        self.btn_dilation.clicked.connect(self._apply_dilation)
        self.btn_dilation.setFixedWidth(80)
        morph_row.addWidget(self.btn_dilation)
        
        self.btn_erosion = QPushButton("Erosion")
        self.btn_erosion.clicked.connect(self._apply_erosion)
        self.btn_erosion.setFixedWidth(80)
        morph_row.addWidget(self.btn_erosion)
        
        self.btn_remove_holes = QPushButton("Remove small holes")
        self.btn_remove_holes.clicked.connect(self._apply_remove_holes)
        self.btn_remove_holes.setFixedWidth(110)
        morph_row.addWidget(self.btn_remove_holes)
        
        self.btn_remove_objects = QPushButton("Remove small objects")
        self.btn_remove_objects.clicked.connect(self._apply_remove_objects)
        self.btn_remove_objects.setFixedWidth(120)
        morph_row.addWidget(self.btn_remove_objects)
        
        layout_ML.addLayout(morph_row)
        
        # ML Mask display/export
        mask_display_row = QHBoxLayout()
        self.btn_show_mask = QPushButton("Show ML mask")
        self.btn_show_mask.clicked.connect(self._show_ml_mask)
        self.btn_show_mask.setFixedWidth(90)
        mask_display_row.addWidget(self.btn_show_mask)
        
        self.btn_export_mask = QPushButton("Export ML mask")
        self.btn_export_mask.clicked.connect(self._export_ml_mask)
        self.btn_export_mask.setFixedWidth(100)
        mask_display_row.addWidget(self.btn_export_mask)
        mask_display_row.addStretch()
        layout_ML.addLayout(mask_display_row)
        
        self.group_ml_tools.setLayout(layout_ML)

        # ============================================================
        #  ADVANCED ACTIONS (GROUP 3)
        # ============================================================

        self.group_advanced_actions = QGroupBox("Advanced Actions")
        layout_PB = QHBoxLayout()
        self.group_advanced_actions.setStyleSheet("QGroupBox { margin-top: 4px; }")
        layout_PB.setContentsMargins(4, 4, 4, 4)
        layout_PB.setSpacing(4)

        self.btn_accept = QPushButton("Accept preview")
        self.btn_restart = QPushButton("Restart editing")

        layout_PB.addWidget(self.btn_accept)
        layout_PB.addWidget(self.btn_restart)

        self.group_advanced_actions.setLayout(layout_PB)

        # ============================================================
        #  C1 — VIDEO DISPLAY
        # ============================================================

        self.label_preview = QLabel("Preview")
        self.label_preview.setAlignment(Qt.AlignCenter)
        self.label_preview.setMinimumSize(480, 360)
        self.label_preview.setMaximumSize(1280, 960)
        self.label_preview.installEventFilter(self)

        # ============================================================
        #  D1 — SAVE + DRIFT
        # ============================================================

        self.group_send_to = QGroupBox("Send To")
        layout_ST = QHBoxLayout()
        self.group_send_to.setStyleSheet("QGroupBox { margin-top: 4px; }")
        layout_ST.setContentsMargins(4, 4, 4, 4)
        layout_ST.setSpacing(4)

        self.btn_send = QPushButton("Drift correction")
        self.btn_open_movitrack = QPushButton("MoviTrack")
        self.btn_save = QPushButton("Save Video")
        self.btn_save_frame = QPushButton("Save frame")

        layout_ST.addWidget(self.btn_send)
        layout_ST.addWidget(self.btn_open_movitrack)
        layout_ST.addWidget(self.btn_save)
        layout_ST.addWidget(self.btn_save_frame)

        self.group_send_to.setLayout(layout_ST)       

        self.group_load_from = QGroupBox("Load from")
        layout_load = QHBoxLayout(self.group_load_from)
        self.btn_load_video = QPushButton("Video...")
        self.btn_video_calibration = QPushButton("Video calibration...")
        self.btn_video_calibration.setEnabled(False)
        layout_load.addWidget(self.btn_load_video)
        layout_load.addWidget(self.btn_video_calibration)

        # ============================================================
        #  B2 — HISTORIAL
        # ============================================================
        self.btn_delete_history = QPushButton()
        self.btn_delete_history.setText("Delete history")

        self.list_history = QListWidget()
        self.list_templates = QListWidget()
        self.list_templates.addItem("HS-AFM standard")
        self.list_templates.itemClicked.connect(self._on_template_clicked)
        delete_history = QHBoxLayout()
        delete_history.addWidget(self.btn_delete_history)
        self.btn_load_template = QPushButton("Load template")
       

        delete_history.addWidget(self.btn_load_template)


        self.meta["processing_templates"]["HS-AFM standard"] = [
            ("plane", {"order": 1, "robust": True, "iters": 3}),
            ("line", {"method": "median", "fit": "offset"}),
            ("median", {"size": 3}),
            ("despike", {"k_sigma": 3, "neigh": 3}),
            ("smooth", {"method": "Gaussian smooth", "sigma": 1.0}),
        ]

        # ============================================================
        #  D2 — DISPLAY + PLAYBACK + METADATA
        # ============================================================

        # Display box
        display_box = QGroupBox("Display")
        display_grid = QGridLayout(display_box)

        self.slider_lower = QSlider(Qt.Horizontal)
        self.slider_upper = QSlider(Qt.Horizontal)
        self.slider_lower.setRange(0, 100)
        self.slider_upper.setRange(0, 100)
        self.slider_upper.setValue(100)
        self.checkbox_overlay =  QCheckBox("Overlay timestamp")
        self.checkbox_overlay_frame = QCheckBox("Overlay frame #")
        self.combo_overlay_text_size = QComboBox()
        self.combo_overlay_text_size.addItems(["Small", "Medium", "Large"])
        self.combo_overlay_text_color = QComboBox()
        self.combo_overlay_text_color.addItems(["White", "Black", "Yellow", "Cyan", "Red"])
        self.checkbox_scale_bar = QCheckBox("Scale bar")
        self.combo_scale_bar_color = QComboBox()
        self.combo_scale_bar_color.addItems(["White", "Black", "Yellow", "Cyan", "Red"])
        self.combo_color_palette = QComboBox()
        self.combo_color_palette.addItems(["Grayscale", "Viridis", "Plasma", "Turbo", "Hot"])
        self.z_grayscale_max_input = QLineEdit()
        self.btn_set_grayscale_median = QPushButton("Set median")
        self.btn_set_grayscale_max = QPushButton("Set max")
        self.btn_auto_scale_z = QPushButton("Auto scale")
        self.btn_auto_scale_z.setToolTip("Set Z min to 0 and adjust Z max to maintain range")

        display_grid.addWidget(QLabel("Lower threshold"), 0, 0)
        display_grid.addWidget(self.slider_lower, 0, 1, 1, 3)
        display_grid.addWidget(QLabel("Upper threshold"), 1, 0)
        display_grid.addWidget(self.slider_upper, 1, 1, 1, 3)
        display_grid.addWidget(self.checkbox_overlay, 2, 0)
        display_grid.addWidget(self.checkbox_overlay_frame, 2, 1)
        display_grid.addWidget(self.checkbox_scale_bar, 3, 0)
        display_grid.addWidget(QLabel("Text size"), 4, 0)
        display_grid.addWidget(self.combo_overlay_text_size, 4, 1)
        display_grid.addWidget(QLabel("Text color"), 4, 2)
        display_grid.addWidget(self.combo_overlay_text_color, 4, 3)
        display_grid.addWidget(QLabel("Scale bar color"), 5, 0)
        display_grid.addWidget(self.combo_scale_bar_color, 5, 1)
        display_grid.addWidget(QLabel("Video palette"), 5, 2)
        display_grid.addWidget(self.combo_color_palette, 5, 3)
        self.label_grayscale_max = QLabel("Grayscale Z max (nm)")
        display_grid.addWidget(self.label_grayscale_max, 6, 0)
        display_grid.addWidget(self.z_grayscale_max_input, 6, 1)
        display_grid.addWidget(self.btn_auto_scale_z, 6, 2)
        display_grid.addWidget(self.btn_set_grayscale_median, 7, 0)
        display_grid.addWidget(self.btn_set_grayscale_max, 7, 1)

        # Playback
        self.btn_prev = QPushButton("Prev")
        self.btn_play = QPushButton("Play")
        self.btn_pause = QPushButton("Pause")
        self.btn_next = QPushButton("Next")
        self.spin_frame = QSpinBox()
        self.slider_time = QSlider(Qt.Horizontal)

        play_row = QHBoxLayout()
        play_row.addWidget(self.btn_prev)
        play_row.addWidget(self.btn_play)
        play_row.addWidget(self.btn_pause)
        play_row.addWidget(self.btn_next)
        play_row.addWidget(QLabel("Frame"))
        play_row.addWidget(self.spin_frame)

        # Speed
        self.speed_input = QLineEdit("1.0")
        self.btn_set_speed = QPushButton("Set speed")
        speed_row = QHBoxLayout()
        speed_row.addWidget(QLabel("Speed"))
        speed_row.addWidget(self.speed_input)
        speed_row.addWidget(self.btn_set_speed)

        # Status + progress
        self.status_label = WrappedLabel("Status: ready")
        self.progress = QProgressBar()
        self.progress.setVisible(False)

        # Metadata panel
        self.meta_frame = QFrame()
        meta_layout = QGridLayout(self.meta_frame)
        self.meta_labels = {}
        self.meta_title_labels = {}

        for i, (label, key) in enumerate([
            ("Num Imgs", "num_imgs"),
            ("y pixels", "y_pixels"),
            ("x pixels", "x_pixels"),
            ("X-Range (nm)", "x_range_nm"),
            ("nm/pixel", "pixel_size_nm"),
            ("Z min (nm)", "z_display_min_nm"),
            ("Z max (nm)", "z_display_max_nm"),
            ("Line/s", "frame_rate"),
            ("FPS", "real_fps"),
            ("Channel", "channel")
        ]):
            title = QLabel(label)
            meta_layout.addWidget(title, i, 0)
            self.meta_title_labels[key] = title
            val = QLabel("-")
            meta_layout.addWidget(val, i, 1)
            self.meta_labels[key] = val

        # ============================================================
        #  CONNECTIONS
        # ============================================================

        self.btn_refresh_files.clicked.connect(lambda: self.populate_parent_combo(self.current_file_or_folder))
        self.btn_up.clicked.connect(self.go_up_one_level)
        self.btn_open_in_explorer.clicked.connect(self.open_selected_folder_in_explorer)
        self.combo_parent_files.currentIndexChanged.connect(lambda _: self.refresh_file_preview())

        self.list_file_preview.itemClicked.connect(self.preview_folder_contents)
        self.list_file_preview.itemDoubleClicked.connect(self.enter_folder)
        self.list_files.itemSelectionChanged.connect(self.on_list_selection_changed)
        self.chk_allow_mixed_sizes.toggled.connect(self._on_toggle_mixed_sizes)

        self.btn_load_template.clicked.connect(self._load_template)

        self.btn_accept.clicked.connect(self.accept_preview)
        self.btn_restart.clicked.connect(self.restart_editing)

        self.btn_delete_history.clicked.connect(self._clear_history)
     

        self.slider_lower.valueChanged.connect(self.on_histogram_slider_changed)
        self.slider_upper.valueChanged.connect(self.on_histogram_slider_changed)
        self.z_grayscale_max_input.editingFinished.connect(self._update_grayscale_z_max)
        self.btn_set_grayscale_median.clicked.connect(self._set_grayscale_to_median)
        self.btn_set_grayscale_max.clicked.connect(self._set_grayscale_to_max)
        self.btn_auto_scale_z.clicked.connect(self._auto_scale_z_range)

        self.btn_prev.clicked.connect(self.prev_frame)
        self.btn_play.clicked.connect(self.start_play)
        self.btn_pause.clicked.connect(self.stop_play)
        self.btn_next.clicked.connect(self.next_frame)
        self.spin_frame.valueChanged.connect(self.on_spin_frame_changed)
        self.slider_time.valueChanged.connect(self.on_slider_time_changed)
        self.btn_set_speed.clicked.connect(self.update_speed)

        self.btn_send.clicked.connect(self.send_to_drift)
        self.btn_load_video.clicked.connect(self.load_video)
        self.btn_video_calibration.clicked.connect(self.edit_video_calibration)
        self.btn_open_movitrack.clicked.connect(self.open_movitrack)
        self.btn_save.clicked.connect(self.save_metadata_and_video)
        self.btn_save_frame.clicked.connect(self.save_frame_and_metadata)
        # ============================================================
        #  SECTIONS A1–D2
        # ============================================================

        explorer_col = QVBoxLayout()
        explorer_col.addLayout(top_bar)
        explorer_col.addLayout(top_buttonsOpen)
        explorer_col.addLayout(top_folders)  
        explorer_col.addWidget(QLabel("Name"))
        explorer_col.addWidget(self.edit_session_name)
        explorer_col.addWidget(self.list_file_preview)
        
        files_col = QVBoxLayout()
        files_col.addWidget(self.list_files)
        files_col.addWidget(self.chk_allow_mixed_sizes)

        filters_col = QVBoxLayout()
        filters_col.addWidget(self.group_advanced_level)
        filters_col.addWidget(self.group_advanced_flat)
        filters_col.addWidget(self.group_advanced_smooth)
        filters_col.addWidget(self.group_advanced_actions)
        

        history_col = QVBoxLayout()
        history_col.addWidget(self.list_history)
        history_col.addWidget(self.btn_delete_history)    
        
        self.label_colorbar = QLabel()
        self.label_colorbar.setAlignment(Qt.AlignCenter)
        self.label_colorbar.setFixedWidth(90)
        self.label_colorbar.setStyleSheet("background: transparent;")
        preview_row = QHBoxLayout()
        preview_row.addWidget(self.label_preview, 1)
        preview_row.addWidget(self.label_colorbar)

        video_col = QVBoxLayout()
        video_col.addLayout(preview_row)

        # -------------------------------
        # Template Builder Panel
        # -------------------------------

        self.template_operations = {
            "Plane leveling": ("plane", {"order": 1, "robust": True, "iters": 2}),
            "Line leveling": ("line", {"method": "median", "fit": "offset"}),
            "Histogram flatten": ("histogram", {"low": 1, "high": 99}),
            "Polynomial flatten": ("polynomial", {"order": 2}),
            "Advanced flatten": ("advanced_flatten", {}),
            "afmlevel Leveling": ("afmlevel_level", {"method": "plane", "polyx": 1, "polyy": 1, "zero_median": True}),
            "Median filter": ("median", {"size": 3}),
            "Despike outliers": ("despike", {"k_sigma": 3.0, "neigh": 3}),
            "Smooth filter": ("smooth", {
                "method": "Gaussian smooth",
                "sigma": 1.0,
                "size": 3, 
                "polyorder": 2
            }),
            "FFT clean": ("fft_clean", {}),
        }
        self.template_operations.update({
            "Set grayscale Z max": ("zmax", {}),
            "afmlevel Leveling (current settings)": ("afmlevel_level", {}),
            "Despike (current settings)": ("despike_current", {}),
            "Smooth (current settings)": ("smooth_current", {}),
            "Detect objects (MaskEditor)": ("detect_objects", {}),
        })

        self.current_template = []

        self.cb_template_op = QComboBox()
        self.cb_template_op.addItems(self.template_operations.keys())

        self.btn_add_template_op = QPushButton("Add operation")
        self.btn_add_template_op.clicked.connect(self._add_template_operation)

        self.template_table = QTableWidget(0, 2)
        self.template_table.setHorizontalHeaderLabels(["Operation", "Parameters"])
        self.template_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.template_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.template_table.setEditTriggers(QAbstractItemView.NoEditTriggers)

        

        self.btn_apply_template = QPushButton("Apply template")
        self.btn_apply_template.clicked.connect(self._apply_current_template)
        self.btn_delete_template_op = QPushButton("Delete selected")
        self.btn_delete_template_op.clicked.connect(self._delete_template_operation)
        
        self.btn_save_template = QPushButton("Save template")
        self.btn_save_template.clicked.connect(self._save_current_template)

        template_col = QVBoxLayout()
        template_col.addWidget(QLabel("Template builder"))
        template_col.addWidget(self.cb_template_op)
        template_col.addWidget(self.btn_add_template_op)
        template_col.addWidget(self.btn_delete_template_op)
        template_col.addWidget(self.template_table)
        template_col.addWidget(self.btn_load_template)
        template_col.addWidget(self.btn_apply_template)
        template_col.addWidget(self.btn_save_template)
       


        meta_col = QVBoxLayout()
        meta_col.addWidget(self.meta_frame)
      

        display_col = QVBoxLayout()
        display_col.addWidget(display_box)
        display_col.addLayout(play_row)
        display_col.addLayout(speed_row)
        display_col.addWidget(self.slider_time)
        display_col.addWidget(self.status_label)
        display_col.addWidget(self.progress)
       
        display_col.addWidget(self.group_load_from)
        display_col.addWidget(self.group_send_to)


        # ============================================================
        #  FINAL GRID LAYOUT
        # ============================================================

        main_layout = QGridLayout()
        self.setLayout(main_layout)

        # Row 1
        main_layout.addLayout(explorer_col, 0, 0)   # A1
        main_layout.addLayout(files_col, 0, 1)    # B1
        main_layout.addLayout(video_col, 0, 2)      # C1
        main_layout.addLayout(meta_col, 0, 3)       # D1

        # Row 2
        main_layout.addLayout(template_col, 1, 0)      # A2
        main_layout.addLayout(filters_col, 1, 1)    # B2
        main_layout.addLayout(display_col, 1, 2)   # C2
        main_layout.addLayout(history_col, 1, 3)    # D2

        # Column stretch (video wider)
        main_layout.setColumnStretch(0, 2)
        main_layout.setColumnStretch(1, 2)
        main_layout.setColumnStretch(2, 3)
        main_layout.setColumnStretch(3, 1)

        # Row stretch
        main_layout.setRowStretch(0, 3)
        main_layout.setRowStretch(1, 5)

        # ============================================================
        #  TIMER + INITIAL LOAD
        # ============================================================

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._advance_frame)

        self.populate_parent_combo(self.current_file_or_folder)


    # -------------------------
    # Loading folder / files
    # -------------------------
    def load_video(self):
        path, _ = open_dialog(
            self, "afm_load_video", "Select video", self.current_file_or_folder or "",
            "Video Files (*.avi *.mp4);;All files (*)")
        if not path:
            return

        base = os.path.splitext(path)[0]
        sidecar = next((p for p in (base + "_metadata.json", base + ".json")
                        if os.path.isfile(p)), None)
        metadata = {}
        if sidecar:
            try:
                with open(sidecar, encoding="utf-8") as fh:
                    metadata = json.load(fh)
                if not isinstance(metadata, dict):
                    raise ValueError("metadata must be a JSON object")
                if "source_metadata" in metadata:
                    metadata = metadata["source_metadata"]
                    if not isinstance(metadata, dict):
                        raise ValueError("source_metadata must be a JSON object")
            except (OSError, ValueError) as exc:
                self.status_label.setText(f"Could not load video metadata: {exc}")
                QMessageBox.warning(self, "Video metadata", f"Could not load video metadata: {exc}")
                return

        cap = cv2.VideoCapture(path)
        try:
            if not cap.isOpened():
                raise ValueError("Could not open video")
            fps = cap.get(cv2.CAP_PROP_FPS)
            frames = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            if not frames:
                raise ValueError("Video contains no readable frames")
            stack = np.stack(frames).astype(np.float32)
        except (ValueError, cv2.error) as exc:
            self.status_label.setText(f"Could not load video: {exc}")
            QMessageBox.warning(self, "Load video", f"Could not load video: {exc}")
            return
        finally:
            cap.release()

        try:
            x_range = self.resolve_meta_value(metadata, "x_range_nm")
            y_range = self.resolve_meta_value(metadata, "y_range_nm")
            pixel_size = self.resolve_meta_value(metadata, "pixel_size_nm")
            source_width = self.resolve_meta_value(metadata, "x_pixels")
            source_height = self.resolve_meta_value(metadata, "y_pixels")
            numeric_metadata = {}
            for key in ("real_fps", "frame_rate"):
                value = self.resolve_meta_value(metadata, key)
                if value is not None:
                    value = float(value)
                    if not np.isfinite(value) or value <= 0:
                        raise ValueError(f"{key} must be positive and finite")
                    numeric_metadata[key] = value
            if x_range is None and pixel_size is not None and source_width:
                x_range = float(pixel_size) * float(source_width)
            if y_range is None and pixel_size is not None and source_height:
                y_range = float(pixel_size) * float(source_height)
            if x_range is not None:
                x_range = float(x_range)
                if not np.isfinite(x_range) or x_range <= 0:
                    raise ValueError("X range must be positive and finite")
            if y_range is not None:
                y_range = float(y_range)
                if not np.isfinite(y_range) or y_range <= 0:
                    raise ValueError("Y range must be positive and finite")
        except (TypeError, ValueError) as exc:
            self.status_label.setText(f"Could not load video metadata: {exc}")
            QMessageBox.warning(self, "Video metadata", f"Could not load video metadata: {exc}")
            return

        self._timer.stop()
        templates = self.meta.get("processing_templates", {})
        self.meta = dict(metadata)
        self.meta["video_source_metadata"] = dict(metadata)
        self.meta["processing_templates"] = templates
        self.meta["processing_history"] = []
        self.meta["_source_format"] = "video"
        self.meta["video_intensity_only"] = True
        self.meta["source_filename"] = path
        self.meta["source_files"] = [path]
        self.meta["num_imgs"] = len(stack)
        self.meta["total_frames"] = len(stack)
        self.meta["y_pixels"], self.meta["x_pixels"] = stack.shape[1:]
        # Encoded video pixels are display intensities, not recoverable AFM heights.
        for key in list(self.meta):
            if key.startswith("z_"):
                del self.meta[key]
        self.meta["z_display_min_nm"] = 0.0
        self.meta["z_display_max_nm"] = 255.0
        self.meta["z_auto_display_max_nm"] = 255.0
        for key in ("real_fps", "frame_rate"):
            for alias in self.meta_aliases[key]:
                self.meta.pop(alias, None)
            if key in numeric_metadata:
                self.meta[key] = numeric_metadata[key]
        if "real_fps" not in self.meta and np.isfinite(fps) and fps > 0:
            self.meta["real_fps"] = float(fps)
        for alias in self.meta_aliases["pixel_size_nm"]:
            self.meta.pop(alias, None)
        if x_range is not None:
            self.meta["x_range_nm"] = x_range
            self.meta["pixel_size_nm"] = x_range / stack.shape[2]
        if y_range is not None:
            self.meta["y_range_nm"] = y_range
        self.original_stack = stack
        self.current_stack = stack.copy()
        self.processed_stack = None
        self.current_frame = 0
        self.list_history.clear()
        self.z_grayscale_max_input.setText("255")
        set_session_name(name_from_path(path))
        self.edit_session_name.setText(get_session_name())
        self.current_file_or_folder = os.path.dirname(path)

        was_blocked = self.list_files.blockSignals(True)
        self.list_files.clear()
        for index in range(len(stack)):
            item = QListWidgetItem(f"{name_from_path(path)}_frame_{index:04d}")
            item.setData(Qt.UserRole, ("video_frame", index))
            self.list_files.addItem(item)
        self.list_files.setCurrentRow(0)
        self.list_files.blockSignals(was_blocked)
        self.spin_frame.setRange(0, len(stack) - 1)
        self.slider_time.setRange(0, len(stack) - 1)
        self.spin_frame.setValue(0)
        self.slider_time.setValue(0)
        self.btn_video_calibration.setEnabled(True)
        self.label_grayscale_max.setText("Grayscale max (a.u.)")
        self.meta_title_labels["z_display_min_nm"].setText("Intensity min (a.u.)")
        self.meta_title_labels["z_display_max_nm"].setText("Intensity max (a.u.)")
        self.update_preview()
        self.update_metadata_panel()
        if sidecar is None:
            warning = "Metadata not found, calibration will not be accurate"
            self.status_label.setText(warning)
            QMessageBox.warning(self, "Video metadata", warning)
        else:
            self.status_label.setText(
                f"Loaded {len(stack)} video frames. Intensities are not calibrated heights.")

    def edit_video_calibration(self):
        if self.meta.get("_source_format") != "video":
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Video calibration")
        layout = QFormLayout(dialog)
        fields = {}
        for label, key in (("X range (nm)", "x_range_nm"), ("Y range (nm)", "y_range_nm"),
                           ("FPS", "real_fps"), ("Lines/s", "frame_rate"),
                           ("Channel", "channel")):
            value = self.resolve_meta_value(self.meta, key)
            field = QLineEdit("" if value is None else str(value))
            fields[key] = field
            layout.addRow(label, field)
        layout.addRow(QLabel("Leave unknown values empty. Video intensities are not physical heights."))
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        layout.addRow(buttons)
        buttons.rejected.connect(dialog.reject)

        def apply_calibration():
            values = {}
            for key, field in fields.items():
                text = field.text().strip()
                if key != "channel" and text:
                    try:
                        value = float(text)
                        if not np.isfinite(value) or value <= 0:
                            raise ValueError
                    except ValueError:
                        QMessageBox.warning(dialog, "Video calibration",
                                            "Numeric calibration values must be positive finite numbers.")
                        return
                    values[key] = value
                elif text:
                    values[key] = text
            for key in fields:
                for alias in self.meta_aliases.get(key, [key]):
                    self.meta.pop(alias, None)
                if key in values:
                    self.meta[key] = values[key]
            for alias in self.meta_aliases["pixel_size_nm"]:
                self.meta.pop(alias, None)
            if "x_range_nm" in values:
                self.meta["pixel_size_nm"] = values["x_range_nm"] / self.current_stack.shape[2]
            self.update_metadata_panel()
            self.update_preview()
            if self._timer.isActive():
                self._timer.setInterval(self._playback_interval_ms())
            self.status_label.setText("Video calibration updated")
            dialog.accept()

        buttons.accepted.connect(apply_calibration)
        dialog.exec()

    def preview_folder_contents(self, item):
        path = item.data(Qt.UserRole)

        if not os.path.isdir(path):
            return

        # 1) JPK
        jpk_files = [f for f in os.listdir(path) if f.lower().endswith(".jpk")]
        if jpk_files:
            generated_tiffs = preload_hsafm_folder(path, path, self._read_metadata_jpk)
            self._populate_from_file_list(generated_tiffs)
            self.status_label.setText(f"Preview folder: {os.path.basename(path)}")
            return

        # --- JPK-QI-IMAGE ---
        qi_files = [f for f in os.listdir(path) if f.lower().endswith(".jpk-qi-image")]
        if qi_files:
            generated_tiffs = []

            for fname in qi_files:
                full = os.path.join(path, fname)
                base = os.path.splitext(full)[0]
                out_json = base + ".json"

                # 1) Check if TIFFs and JSON already exist
                tiffs = [
                    os.path.join(path, f)
                    for f in os.listdir(path)
                    if f == os.path.basename(base) + ".tif"
                ]

                if os.path.exists(out_json) and tiffs:
                    try:
                        with open(out_json, "r") as jf:
                            cache_ok = bool(json.load(jf).get("qi_height_calibrated"))
                    except Exception:
                        cache_ok = False
                    if cache_ok:
                        generated_tiffs.extend(tiffs)
                        continue

                # 2) Convert using _read_file_to_frames
                try:
                    frames, meta = self._read_file_to_frames(full)
                except Exception as e:
                    print(f"Error preprocessing {fname}: {e}")
                    continue

                # 3) Save generated TIFFs (one per QI)
                tif_path = base + ".tif"
                tifffile.imwrite(tif_path, frames[0].astype(np.float32))
                generated_tiffs.append(tif_path)

            # 4) Show TIFFs in the bottom panel
            self._populate_from_file_list(generated_tiffs)
            self.status_label.setText(f"Preview folder: {os.path.basename(path)}")
            return

        # --- ASD ---
        asd_files = [f for f in os.listdir(path) if f.lower().endswith(".asd")]
        if asd_files:
            generated_tiffs = []

            for fname in asd_files:
                full = os.path.join(path, fname)
                cached = _find_asd_cache(full)
                if cached is not None:
                    generated_tiffs.extend(cached[1])
                    continue

                # 3) Load ASD, remove its Z offset, and refresh the TIFF cache.
                tiffs, meta = _load_and_cache_asd(full)
                print(f"Debug: real_fps = {meta.get('real_fps', 'N/A')}")
                generated_tiffs.extend(tiffs)

            self._populate_from_file_list(generated_tiffs)
            self.status_label.setText(f"Preview folder: {os.path.basename(path)}")
            return

        # 3) STP
        stp_files = [f for f in os.listdir(path) if f.lower().endswith((".stp", ".spm", ".stm"))]
        if stp_files:
            generated_tiffs = []
            for fname in stp_files:
                full = os.path.join(path, fname)
                base = os.path.splitext(full)[0]
                out_json = base + ".json"

                if os.path.exists(out_json):
                    with open(out_json, "r", encoding="utf-8") as metadata_file:
                        meta = json.load(metadata_file)
                    tiffs = sorted([
                        os.path.join(path, f)
                        for f in os.listdir(path)
                        if f.startswith(os.path.basename(base) + "_frame") and f.lower().endswith(".tif")
                    ])
                    if len(tiffs) == 1:
                        if "z_scale_max_nm" not in meta:
                            meta = _persist_z_scale_metadata(meta, tifffile.imread(tiffs[0]), out_json)
                        generated_tiffs.extend(tiffs)
                        continue

                image, px_nm = load_spm(full, channel="Height")
                frames = image[np.newaxis, :]

                meta = {
                    "pixel_size_nm": px_nm,
                    "x_pixels": frames.shape[2],
                    "y_pixels": frames.shape[1],
                    "x_range_nm": frames.shape[2] * px_nm,
                    "y_range_nm": frames.shape[1] * px_nm,
                    "frame_rate": None,
                    "channel": "Height",
                    "num_imgs": frames.shape[0]
                }
                meta = _persist_z_scale_metadata(meta, frames, out_json)

                for i, frame in enumerate(frames):
                    tif_path = f"{base}_frame{i}.tif"
                    if not os.path.exists(tif_path):
                        tifffile.imwrite(tif_path, frame.astype(np.float32))
                    generated_tiffs.append(tif_path)

            self._populate_from_file_list(generated_tiffs)
            self.status_label.setText(f"Preview folder: {os.path.basename(path)}")
            return

        # 4) Normal TIFF/AVI
        self.list_files.clear()
        tif_files = []
        for name in os.listdir(path):
            full = os.path.join(path, name)
            if name.lower().endswith((".tif", ".avi")):
                it = QListWidgetItem(name)
                it.setData(Qt.UserRole, full)
                self.list_files.addItem(it)
                tif_files.append(full)

        if tif_files:
            self._populate_from_file_list(tif_files)

        self.status_label.setText(f"Preview folder: {os.path.basename(path)}")

    def _preprocess_folder_if_needed(self, folder):
        supported = [
            f for f in os.listdir(folder)
            if f.lower().endswith((".asd", ".jpk-qi-image", ".jpk"))
        ]

        if not supported:
            return

        # Refresh ASD TIFFs created by older versions that retained the Z offset.
        asd_files = [f for f in supported if f.lower().endswith(".asd")]
        if asd_files:
            for fname in asd_files:
                full_path = os.path.join(folder, fname)
                if _find_asd_cache(full_path) is None:
                    _load_and_cache_asd(full_path)
            return

        import random
        sample = random.choice(supported)
        sample_path = os.path.join(folder, sample)
        base = os.path.splitext(sample_path)[0]

        json_path = base + ".json"

        # --- TIFF según tipo ---
        if sample.lower().endswith(".asd"):
            tif_path = base + "_frame0000.tif"

        elif sample.lower().endswith(".jpk-qi-image"):
            tif_path = base + ".tif"

            # ⭐ Additional check for qi:
            # If JSON exists and there is AT LEAST ONE TIFF in the folder → folder already preprocessed
            any_tiff = any(
                f.lower().endswith(".tif")
                for f in os.listdir(folder)
            )

            # Caches without the calibration flag hold wrong heights → regenerate
            cache_ok = False
            if os.path.exists(json_path) and any_tiff:
                try:
                    with open(json_path, "r") as f:
                        cache_ok = bool(json.load(f).get("qi_height_calibrated"))
                except Exception:
                    cache_ok = False

            if cache_ok:
                print("Folder already preprocessed (QI).")
                return

        else:  # .jpk
            tif_path = None

        # --- Standard detection ---
        if sample.lower().endswith(".jpk"):
            already_converted = os.path.exists(json_path)
        else:
            already_converted = os.path.exists(json_path) and os.path.exists(tif_path)

        if already_converted:
            print("Folder already preprocessed.")
            return

        print("Folder NOT preprocessed. Converting all supported files...")

        for fname in supported:
            full_path = os.path.join(folder, fname)
            try:
                frames, meta = self._read_file_to_frames(full_path)
            except Exception as e:
                print(f"Error preprocessing {fname}: {e}")

    def enter_folder(self, item):
        path = item.data(Qt.UserRole)

        if not os.path.isdir(path):
            return

        self.current_folder = path
        self.current_file_or_folder = path

        # ⭐ AUTOMATIC PREPROCESSING WHEN SELECTING THE FOLDER
        self._preprocess_folder_if_needed(path)

        # ⭐ TOP PANEL: ONLY folders
        self.list_file_preview.clear()
        for name in os.listdir(path):
            full = os.path.join(path, name)
            if os.path.isdir(full):
                it = QListWidgetItem(name)
                it.setData(Qt.UserRole, full)
                self.list_file_preview.addItem(it)

        # ⭐ BOTTOM PANEL: ONLY TIFF and AVI
        self.list_files.clear()
        tif_files = []

        for name in os.listdir(path):
            full = os.path.join(path, name)
            if os.path.isfile(full) and name.lower().endswith((".tif", ".avi")):
                it = QListWidgetItem(name)
                it.setData(Qt.UserRole, full)
                self.list_files.addItem(it)
                tif_files.append(full)

        # ⭐ thumbnails
        self._populate_from_file_list(tif_files)

        # Automatically select the first file if it exists
        if self.list_files.count() > 0:
            self.list_files.setCurrentRow(0)


      
    def go_up_one_level(self):
        # Current folder of the explorer
        base = getattr(self, "current_file_or_folder", os.getcwd())

        # Go up one level
        parent = os.path.dirname(base.rstrip(os.sep))

        # If it exists and is a folder, update explorer
        if parent and os.path.isdir(parent):
            self.current_file_or_folder = parent
            self.populate_parent_combo(parent)

    def open_folder_or_files(self):
        folder = folder_dialog(self, "afm_folder", "Select folder with AFM files")

        if folder:
            self.status_label.setText(f"Preloading HS-AFM folder: {folder}")
            QApplication.processEvents()

            # Folder where we will save TIFF + JSON
            output_folder = os.path.join(folder, "_preloaded")
            os.makedirs(output_folder, exist_ok=True)

            # Run preloader
            try:
                generated_tiffs = preload_hsafm_folder(folder, output_folder, self._read_metadata_jpk)
            except Exception as e:
                self.status_label.setText(f"Preloader error: {e}")
                return

            # ⭐ CHANGE CURRENT FOLDER TO _preloaded ⭐
            self.current_folder = output_folder

            # ⭐ REFRESH EXPLORER TO SHOW TIFF ⭐
            self.populate_parent_combo(output_folder)

            # ⭐ SHOW TIFF IN BOTTOM PANEL ⭐
            self._populate_from_file_list(generated_tiffs)

            return

        # If the user selects individual files
        filters = (
            "Preloaded AFM TIFF (*.tif);;"
            "Video files (*.avi *.mp4 *.mov);;"
            "HDF5 files (*.h5 *.hdf5);;"
            "NumPy files (*.npy *.npz);;"
            "All files (*)"
        )

        paths, _ = open_files_dialog(self, "afm_open_files", "Open AFM files", "", filters)
        if not paths:
            return

        paths = [p for p in paths if not p.lower().endswith(".jpk")]

        self.status_label.setText("Loading selected files...")
        QApplication.processEvents()

        self._populate_from_file_list(paths)

    def _populate_from_folder(self, folder):
        
        if not os.path.isdir(folder):
            return

        # ⭐ AUTOMATIC PREPROCESSING
        self._preprocess_folder_if_needed(folder)

        # ⭐ BOTTOM PANEL: ONLY TIFF and AVI
        self.list_files.clear()
        tif_files = []

        for name in sorted(os.listdir(folder)):
            full = os.path.join(folder, name)
            if os.path.isfile(full) and name.lower().endswith((".tif", ".avi")):
                it = QListWidgetItem(name)
                it.setData(Qt.UserRole, full)
                self.list_files.addItem(it)
                tif_files.append(full)

        # ⭐ thumbnails
        self._populate_from_file_list(tif_files)

        if self.list_files.count() > 0:
            self.list_files.setCurrentRow(0)


    def _populate_from_file_list(self, paths):
        paths = [p for p in paths if not p.lower().endswith(".jpk")]
        previous_signal_state = self.list_files.blockSignals(True)
        self.list_files.clear()
        self._file_index = []
        # Reset per-selection metadata but keep templates and remembered folders
        persistent = {k: v for k, v in self.meta.items()
                      if k == "processing_templates" or k.startswith("last_")}
        self.meta = persistent
        if not isinstance(self.meta.get("processing_templates"), dict):
            self.meta["processing_templates"] = {}

        # ------------------------------------------------------------
        # SIZE FILTER (only if mixed sizes are NOT allowed)
        # ------------------------------------------------------------
        if not self.chk_allow_mixed_sizes.isChecked():
            ref_shape = None
            filtered_paths = []

            for p in paths:
                try:
                    img = tifffile.imread(p)

                    # Normalizar forma
                    if img.ndim == 2:
                        shape = img.shape
                    elif img.ndim == 3:
                        shape = img.shape[1:]
                    else:
                        continue

                    # Primera imagen define el tamaño de referencia
                    if ref_shape is None:
                        ref_shape = shape

                    # Aceptar solo si coincide
                    if shape == ref_shape:
                        filtered_paths.append(p)

                except Exception:
                    continue

            # Replace paths with the filtered ones
            paths = filtered_paths

            # If none remain → DO NOT populate the list
            if not paths:
                self.status_label.setText(
                    "Modo estricto: no se encontraron imágenes con el mismo tamaño."
                )
                self.list_files.blockSignals(previous_signal_state)
                return

        # ------------------------------------------------------------
        # Base name of the original video (first file in the list)
        # ------------------------------------------------------------
        if paths:
            first = paths[0]
            self.meta["source_name"] = os.path.splitext(os.path.basename(first))[0]

        # ------------------------------------------------------------
        # Fill list with thumbnails and metadata
        # ------------------------------------------------------------
        for p in paths:
            try:
                # -----------------------------
                # 1) Quick thumbnail with cache
                # -----------------------------
                if p not in self.thumbnail_cache:
                    try:
                        thumb = tifffile.imread(p, key=0)
                        thumb_small = cv2.resize(thumb, (48, 48))
                        self.thumbnail_cache[p] = thumb_small
                    except Exception:
                        self.thumbnail_cache[p] = np.zeros((48, 48), dtype=np.uint8)

                thumb_small = self.thumbnail_cache[p]
                qimg = numpy_to_qimage(thumb_small)

                # Crear item de la lista
                item = QListWidgetItem(QIcon(QPixmap.fromImage(qimg)), os.path.basename(p))
                item.setData(Qt.UserRole, p)
                self.list_files.addItem(item)
                self._file_index.append(p)

                # -----------------------------
                # 2) Load metadata from global JSON
                # -----------------------------
                base = os.path.splitext(p)[0]
                json_guess = base.split("_frame")[0] + ".json"

                if os.path.exists(json_guess):
                    try:
                        with open(json_guess, "r") as f:
                            asd_meta = json.load(f)

                        for panel_key in self.meta_aliases.keys():
                            val = self.resolve_meta_value(asd_meta, panel_key)
                            if val is not None:
                                self.meta[panel_key] = val

                    except Exception as e:
                        print("DEBUG: error reading JSON .ASD:", e)  # Debug: error reading JSON .ASD

                # -----------------------------
                # 3) Extended metadata (JPK/STP/etc)
                # -----------------------------
                extra_meta = self._read_metadata_jpk(p)
                if isinstance(extra_meta, dict):
                    for panel_key in self.meta_aliases.keys():
                        val = self.resolve_meta_value(extra_meta, panel_key)
                        if val is not None:
                            self.meta[panel_key] = val

            except Exception as e:
                item = QListWidgetItem(f"{os.path.basename(p)}  —  ERROR: {e}")
                item.setData(Qt.UserRole, p)
                self.list_files.addItem(item)

        # ------------------------------------------------------------
        # 4) Update metadata panel
        # ------------------------------------------------------------
        self.list_files.blockSignals(previous_signal_state)
        self.update_metadata_panel()
        self.status_label.setText(
            f"Found {len(self._file_index)} files. Select one or more to build the video."
        )


    def resolve_meta_value(self, dict, key):
        """
        Devuelve el valor del metadato 'key' buscando en todas sus equivalencias.
        """
        aliases = self.meta_aliases.get(key, [key])
        for name in aliases:
            if name in dict:
                return dict[name]
        return None
    
    def _read_metadata_jpk(self, path):
        """
        Read metadata from generated JPK, ASD, STP/SPM, and TIFF files.
        Always returns a dictionary.
        """
        meta = {}

        path_lower = path.lower()
        base = os.path.splitext(path)[0]
        json_path = base + ".json"
       

        # 1) If associated JSON exists → use it directly
        if os.path.exists(json_path):
            try:
                with open(json_path, "r") as f:
                    return json.load(f)
            except Exception as e:
                print("DEBUG error reading JSON:", e)

        # 2) STP/SPM → generated JSON in preview_folder_contents
        if path_lower.endswith((".stp", ".spm", ".stm")):
            return {}

        # 3) ASD → generated JSON in preview_folder_contents
        if path_lower.endswith(".asd"):
            return {}

        # 4) Normal TIFF → try to read global JSON
        if path_lower.endswith(".tif"):
            out_json = base + ".json"
            if os.path.exists(out_json):
                try:
                    with open(out_json, "r") as f:
                        return json.load(f)
                except Exception as e:
                    print("DEBUG error reading JSON:", e)
                    return {}
            frame_match = re.match(r"^(.*)_frame\d+$", base, re.IGNORECASE)
            if frame_match and os.path.exists(frame_match.group(1) + ".asd"):
                global_json = frame_match.group(1) + ".json"
                if os.path.exists(global_json):
                    try:
                        with open(global_json, "r") as f:
                            return json.load(f)
                    except Exception as e:
                        print("DEBUG error reading ASD JSON:", e)
            return {}

        # 5) JPK and JPK-QI-IMAGE → original full logic
        if path_lower.endswith(".jpk") or path_lower.endswith(".jpk-qi-image"):
            scan_fields = {
                "x_origin_nm": 32832,
                "y_origin_nm": 32833,
                "x_range_nm": 32834,
                "y_range_nm": 32835,
                "x_pixels": 32838,
                "y_pixels": 32839,
                "frame_rate": 32841,
            }

            cantilever_keys = {
                "amplitude",
                "calibration-environment",
                "cantilever-id",
                "cantilever-name",
                "defined",
                "frequency",
                "geometry",
                "qFactor",
                "sensitivity",
                "spring-constant",
            }

            feedback_keys = {
                "setpoint-feedback-settings.relative-setpoint"
            }
            

            def extract_scan(tags):
                scan = {}
                for key, code in scan_fields.items():
                    value = tags.get(code)
                    if value is None:
                        continue
                    try:
                        if "nm" in key:
                            val = float(value)
                            scan[key] = val * 1e9 if val < 1 else val
                        elif "pixels" in key:
                            scan[key] = int(value)
                        else:
                            scan[key] = float(value)
                    except Exception:
                        pass
                return scan

            def extract_cantilever_and_feedback(text):
                cantilever = {}
                feedback = {}
                for line in text.splitlines():
                    if ":" not in line:
                        continue
                    key, value = line.split(":", 1)
                    key = key.strip()
                    value = value.strip()
                    if key.startswith("cantilever-calibration-info."):
                        short = key.replace("cantilever-calibration-info.", "")
                        if short in cantilever_keys:
                            cantilever[short] = value
                    if key.startswith("feedback-mode.setpoint-feedback-settings."):
                        short = key.replace("feedback-mode.setpoint-feedback-settings.", "")
                        full_key = f"setpoint-feedback-settings.{short}"
                        if full_key in feedback_keys:
                            feedback[full_key] = value
                return cantilever, feedback

            try:
                with tifffile.TiffFile(path) as tif:
                    scan = {}
                    cantilever = {}
                    feedback = {}

                    for page in tif.pages:
                        tags = {tag.code: tag.value for tag in page.tags.values()}

                        if not scan:
                            scan = extract_scan(tags)

                        for value in tags.values():
                            if isinstance(value, str) and "cantilever-calibration-info" in value:
                                c, f = extract_cantilever_and_feedback(value)
                                cantilever.update(c)
                                feedback.update(f)

                    meta.update(scan)
                    meta.update(cantilever)
                    meta.update(feedback)

                    if "channel" not in meta and "channel1" in meta:
                        meta["channel"] = meta["channel1"]
                    elif "channel" not in meta and "channel1" not in meta:
                        meta["channel"] = None

                    # --- Convert Z only if it comes from JPK-QI-IMAGE ---
                    if path_lower.endswith(".jpk-qi-image"):
                        if "z_piezo_extension" in meta:
                            ext = float(meta["z_piezo_extension"])
                            gain = float(meta.get("z_piezo_gain", 1.0))

                            # Convert to nm once
                            ext_nm = ext * 1e9

                            # Store extension but DO NOT override display range
                            meta["z_piezo_extension"] = ext_nm
                            print("DEBUG QI META:", meta)
                            print("DEBUG Z PIEZO EXTENSION (nm):", ext_nm)
                            print("DEBUG Z PIEZO GAIN:", gain)

                    print("DEBUG META AFTER QI PROCESS:", meta)

                    return meta

            except Exception:
                return {}

        # 6) Other formats → no metadata
        return {}

    def _is_metadata_frame(self, frame):
        # If the first bytes are ASCII → it's metadata
        flat = frame.ravel()
        return all(32 <= v <= 126 for v in flat[:20])

    def _parse_metadata_frame(self, frame):
        flat = frame.ravel()

        # Read until finding a byte 0 (end of JSON)
        end = np.where(flat == 0)[0]
        if len(end) > 0:
            end = end[0]
        else:
            end = len(flat)

        meta_bytes = bytes(flat[:end])
        try:
            meta_json = meta_bytes.decode("utf-8")
            return json.loads(meta_json)
        except:
            return {}
    def build_stack_from_tiffs(self, selected_tiffs):
        frames = []
        metas = []

        for tiff_path in selected_tiffs:
            frame, meta = self.load_tiff_with_metadata(tiff_path)
            frames.append(frame)
            metas.append(meta)

        stack = np.stack(frames)
        return stack, metas
    def load_tiff_with_metadata(self, tiff_path):
        frame = tifffile.imread(tiff_path)

        base = os.path.splitext(tiff_path)[0]


        # --- Possible original files ---
        jpk_path = base + ".jpk"
        qi_path  = base + ".jpk-qi-image"
        asd_path = base + ".asd"

        # --- JSON global ---
        json_path = base + ".json"

        # 1) If JSON exists → use it
        if os.path.exists(json_path):
            with open(json_path, "r") as f:
                meta = json.load(f)

        # 2) If JPK file exists → read JPK metadata (original)
        elif os.path.exists(jpk_path):
            meta = self._read_metadata_jpk(jpk_path)

        # 3) If JPK-QI-IMAGE file exists → read JPK metadata
        elif os.path.exists(qi_path):
            meta = self._read_metadata_jpk(qi_path)

        # 4) If ASD file exists → read ASD metadata
        elif os.path.exists(asd_path):
            meta = self._read_metadata_jpk(asd_path)

        # 5) If nothing exists → empty
        else:
            meta = {}

        meta = dict(meta or {})

        # --- Mark source format ---
        if os.path.isfile(jpk_path):
            meta["_source_format"] = "jpk"
        elif os.path.isfile(qi_path):
            meta["_source_format"] = "jpk"
        elif os.path.isfile(asd_path):
            meta["_source_format"] = "asd"

        return frame, meta


    def _read_file_to_frames(self, p):
        ext = os.path.splitext(p)[1].lower()

        # ------------------------------------------------------------
        # Special routes that are maintained
        # ------------------------------------------------------------
        if ext == ".asd":
            cached = _read_asd_cache(p)
            if cached is not None:
                return cached[0], cached[1]
            result = load_asd(p, channel="TP")
            frames, meta = _zero_asd_z_offset(result[0], dict(result[2] or {}))
            return frames, meta

        if ext in (".stp", ".spm", ".stm"):
            return self._load_stp_spm(p)

        if ext in (".h5", ".hdf5"):
            return self._load_hdf5(p)

        if ext == ".avi":
            return self._load_avi(p)

        # ------------------------------------------------------------
        # SPECIAL ROUTE FOR .jpk-qi-image → convert to TIFF + JSON
        # ------------------------------------------------------------
        if p.lower().endswith(".jpk-qi-image"):
            base = os.path.splitext(p)[0]
            out_json = base + ".json"
            tif_name = os.path.basename(base) + ".tif"
            tif_path = os.path.join(os.path.dirname(p), tif_name)

            # ------------------------------------------------------------
            # If TIFF and JSON already exist → do not reprocess
            # ------------------------------------------------------------
            if os.path.exists(tif_path) and os.path.exists(out_json):
                with open(out_json, "r") as f:
                    meta = json.load(f)
                # Caches written before the calibration fix hold wrong heights
                if meta.get("qi_height_calibrated"):
                    frame = tifffile.imread(tif_path)
                    return np.array([frame]), meta

            # ------------------------------------------------------------
            # Read metadata from the original .jpk-qi-image file
            # ------------------------------------------------------------
            meta = self._read_metadata_jpk(p)
            # ------------------------------------------------------------
            # Use the "Height" channel with its own linear calibration:
            # height_m = raw * multiplier + offset  (JPK tags 33076/33077)
            # ------------------------------------------------------------
            with tifffile.TiffFile(p) as tif:
                def _slot(pg):
                    for mult, off in ((33076, 33077), (33028, 33029), (33004, 33005)):
                        if mult in pg.tags and off in pg.tags:
                            m, o = pg.tags[mult].value, pg.tags[off].value
                            if isinstance(m, (int, float)) and isinstance(o, (int, float)):
                                return float(m), float(o)
                    return None

                candidates = [pg for pg in tif.pages
                              if pg.dtype.kind in "iu" and pg.dtype.itemsize >= 2 and _slot(pg)]
                named = [pg for pg in candidates
                         if pg.tags.get(32848) is not None and str(pg.tags[32848].value) == "height"]
                best_page = (named or candidates or [None])[0]
                if best_page is None:
                    raise ValueError("No calibrated height channel found in QI file")

                raw = best_page.asarray().astype(np.float64)
                mult, off = _slot(best_page)
                frame_nm = (raw * mult + off) * 1e9
                # Relative height: lowest point at 0 nm
                frame = (frame_nm - np.nanmin(frame_nm)).astype(np.float32)
                meta["qi_height_calibrated"] = True
                print("DEBUG QI HEIGHT RANGE (nm):", float(np.nanmin(frame)), float(np.nanmax(frame)))


                
            # ------------------------------------------------------------
            # Save TIFF without _frameXXXX
            # ------------------------------------------------------------
            tifffile.imwrite(tif_path, frame.astype(np.float32))

            # ------------------------------------------------------------
            # Save JSON with complete metadata
            # ------------------------------------------------------------
            with open(out_json, "w") as f:
                json.dump(meta, f, indent=2)

            return np.array([frame]), meta

        # ------------------------------------------------------------
        # MINIMALIST UNIFIED ROUTE FOR TIFF / JPK
        # ------------------------------------------------------------
        if ext in (".tif", ".jpk"):
            frame = tifffile.imread(p)
            meta = self._read_metadata_jpk(p)
            return np.array([frame]), meta
       
        # ------------------------------------------------------------
        # Unsupported format
        # ------------------------------------------------------------
        raise ValueError("Unsupported file format")

            
    def _make_thumbnail(self, frame, thumb_w=260, thumb_h=260):
        """
        Create a safe thumbnail from any type of frame.
        Uses frame_to_qimage_safe to normalize and copy data.
        """
        try:
            # Ensure we work with a copy and manageable type
            img = np.asarray(frame)
            qimg = frame_to_qimage_safe(img)
            pix = QPixmap.fromImage(qimg)
            pix = pix.scaled(thumb_w, thumb_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            return pix
        except Exception:
            return QPixmap(thumb_w, thumb_h)

    def update_metadata_json(self, path, extra_meta, read_metadata_func):
        base = os.path.splitext(path)[0]
        frame_json = base + ".json"
        global_json = base.split("_frame")[0] + ".json"

        # 1) Read COMPLETE metadata from the original file (ASD/JPK)
        # Always read the original global JSON from the ASD
        if os.path.exists(global_json):
            with open(global_json, "r") as f:
                original_meta = json.load(f)
        else:
            original_meta = {}
        # 2) Merge complete metadata + per-frame metadata
        merged = {**original_meta, **extra_meta}

        # 3) Save per-frame JSON with ALL metadata
        with open(frame_json, "w") as f:
            json.dump(merged, f, indent=4)

        # 4) Keep global JSON intact (do not touch it)
        return merged

    def update_metadata_panel(self):
        # Update the metadata panel with current metadata values

        # --- Num Imgs ---
        num_imgs = self.resolve_meta_value(self.meta, "num_imgs")
        if num_imgs is None and self.original_stack is not None:
            num_imgs = self.original_stack.shape[0]
        self.meta_labels["num_imgs"].setText(str(num_imgs) if num_imgs is not None else "-")

        # --- X/Y pixels ---
        x_pixels = self.resolve_meta_value(self.meta, "x_pixels")
        y_pixels = self.resolve_meta_value(self.meta, "y_pixels")

        if (x_pixels is None or y_pixels is None) and self.original_stack is not None:
            y_pixels = self.original_stack.shape[-2]
            x_pixels = self.original_stack.shape[-1]

        self.meta_labels["x_pixels"].setText(f"{int(round(x_pixels))}" if x_pixels is not None else "-")
        self.meta_labels["y_pixels"].setText(f"{int(round(y_pixels))}" if y_pixels is not None else "-")


        # --- real FPS ---
        real_fps = self.resolve_meta_value(self.meta, "real_fps")

        self.meta_labels["real_fps"].setText(f"{real_fps:.3f}" if real_fps is not None else "-")

        # --- X-Range (nm) ---
        x_range = self.resolve_meta_value(self.meta, "x_range_nm")
        self.meta_labels["x_range_nm"].setText(f"{int(round(x_range))}" if x_range is not None else "-")

        # --- Z min / Z max ---
        z_min = self.resolve_meta_value(self.meta, "z_display_min_nm")
        z_max = self.resolve_meta_value(self.meta, "z_display_max_nm")
        if z_min is None:
            z_min = self.resolve_meta_value(self.meta, "z_data_min_nm")
        if z_max is None:
            z_max = self.resolve_meta_value(self.meta, "z_data_max_nm")

        self.meta_labels["z_display_min_nm"].setText(
            f"{float(z_min):.2f}" if z_min is not None else "-"
        )

        self.meta_labels["z_display_max_nm"].setText(
            f"{float(z_max):.2f}" if z_max is not None else "-"
        )


        # --- Frame rate (raw) ---
        frame_rate = self.resolve_meta_value(self.meta, "frame_rate")
        self.meta_labels["frame_rate"].setText(str(frame_rate) if frame_rate is not None else "-")

        # --- Channel ---
        channel = self.resolve_meta_value(self.meta, "channel")
        self.meta_labels["channel"].setText(str(channel) if channel not in (None, "unknown") else "-")

        # --- Pixel size (nm/pixel) ---
        pixel_size = self.resolve_meta_value(self.meta, "pixel_size_nm")
        if pixel_size is None and x_range is not None and x_pixels not in (None, 0):
            pixel_size = x_range / x_pixels

        self.meta_labels["pixel_size_nm"].setText(
            f"{pixel_size:.2f}" if pixel_size is not None else "-"
        )

    def open_selected_folder_in_explorer(self):
        folder = folder_dialog(self, "afm_explore", "Select folder to explore")

        if folder:
            self.meta["last_open_folder_dir"] = folder
            self.current_file_or_folder = folder
            self.populate_parent_combo(folder)

    def populate_list(self):
        self.list_files.clearSelection()
        if self.original_stack is None:
            return
        n = len(self.original_stack)
        self.spin_frame.setMaximum(max(0, n - 1))
        self.slider_time.setMaximum(max(0, n - 1))
        self.current_frame = 0

    def populate_parent_combo(self, folder):
        """
        Muestra en el panel superior la carpeta que contiene los archivos del panel inferior.
        """
        if not folder or not os.path.isdir(folder):
            return

        self.current_file_or_folder = folder

        # Clear combo box
        self.combo_parent_files.clear()

        # Add current folder
        self.combo_parent_files.addItem(folder)

        # Add folder contents
        for entry in sorted(os.listdir(folder)):
            full_path = os.path.join(folder, entry)
            basename = os.path.basename(full_path)
            display_text = f".../{basename}"

            self.combo_parent_files.addItem(display_text)
            self.combo_parent_files.setItemData(self.combo_parent_files.count()-1, full_path)

        # Update lower panel if something is selected
        self.refresh_file_preview()

    def refresh_file_preview(self):
        """
        Show the contents of the selected folder in the upper panel.
        """
        folder = self.combo_parent_files.currentText()

        if not os.path.isdir(folder):
            self.list_file_preview.clear()
            return

        # ⭐ AUTOMATIC PREPROCESSING WHEN SELECTING THE FOLDER IN THE COMBO
        self._preprocess_folder_if_needed(folder)

        self.list_file_preview.clear()

        for entry in sorted(os.listdir(folder)):
            full_path = os.path.join(folder, entry)

            icon = QIcon.fromTheme("folder") if os.path.isdir(full_path) else QIcon.fromTheme("text-x-generic")

            item = QListWidgetItem(icon, entry)
            item.setData(Qt.UserRole, full_path)
            self.list_file_preview.addItem(item)

        # ⭐ LOWER PANEL: fill with TIFF/AVI from the folder
        self.list_files.clear()
        tif_files = []

        for entry in sorted(os.listdir(folder)):
            full_path = os.path.join(folder, entry)
            if os.path.isfile(full_path) and entry.lower().endswith((".tif", ".avi")):
                it = QListWidgetItem(entry)
                it.setData(Qt.UserRole, full_path)
                self.list_files.addItem(it)
                tif_files.append(full_path)

        # thumbnails
        self._populate_from_file_list(tif_files)

        if self.list_files.count() > 0:
            self.list_files.setCurrentRow(0)


    # -------------------------
    # Selection handler (now implemented)
    # -------------------------
    def on_preview_activated(self, item):
        path = item.data(Qt.UserRole)

        if os.path.isdir(path):
            # Mostrar archivos AFM dentro de esa carpeta
            self._populate_from_folder(path)
            self.current_file_or_folder = path
            self.populate_parent_combo(path)

    def on_list_selection_changed(self):
        selected_items = self.list_files.selectedItems()
        if not selected_items:
            return

        current = self.list_files.currentItem()
        data = current.data(Qt.UserRole) if current else None
        if isinstance(data, (tuple, list)) and len(data) == 2 and data[0] == "video_frame":
            self.current_frame = int(data[1])
            self.spin_frame.setValue(self.current_frame)
            self.slider_time.setValue(self.current_frame)
            self.update_preview()
            return

        sel_paths = sorted(
            (it.data(Qt.UserRole) for it in selected_items if it.data(Qt.UserRole)),
            key=_natural_path_key,
        )
        if not sel_paths:
            self.status_label.setText("No valid files selected.")
            return
    
        all_frames = []
        total_frames = 0
        file_metas = []
    
        for p in sel_paths:
            try:
                img, file_meta = self._read_file_to_frames(p)
    
                if img.ndim == 2:
                    img = img[np.newaxis, ...]
                elif img.ndim != 3:
                    raise ValueError(f"Invalid TIFF shape: {img.shape}")
    
                if (file_meta or {}).get("_source_format") == "jpk":
                    img = _zero_baseline_per_frame(img)
    
                all_frames.append(img)
                file_metas.append(file_meta or {})
                total_frames += img.shape[0]
    
            except Exception as e:
                self.status_label.setText(f"Error loading {os.path.basename(p)}: {e}")
                return
        try:
            # --- Protection against different sizes ---
            if self.chk_allow_mixed_sizes.isChecked():
                if len(all_frames) > 1:
                    self.status_label.setText(
                        "Cannot concatenate multiple files when 'mixed sizes' is enabled."
                    )
                    return
                # If there's only one, no problem
                new_stack = all_frames[0].astype(np.float32)
            else:
                # Strict mode: check that all frames have the same size
                shapes = [f.shape[1:] for f in all_frames]  # (H, W)
                if len(set(shapes)) != 1:
                    self.status_label.setText(
                        "Selected files have different sizes. Disable 'mixed sizes' to view them individually."
                    )
                    return

                new_stack = np.concatenate(all_frames, axis=0).astype(np.float32)

        except Exception as e:
            self.status_label.setText(f"Error concatenating selected frames: {e}")
            return

        self.original_stack = new_stack.astype(np.float32)
        self.current_stack = self.original_stack.copy()
        self.processed_stack = None
        self.current_frame = 0
        self.btn_video_calibration.setEnabled(False)
        self.label_grayscale_max.setText("Grayscale Z max (nm)")
        self.meta_title_labels["z_display_min_nm"].setText("Z min (nm)")
        self.meta_title_labels["z_display_max_nm"].setText("Z max (nm)")
        self.list_history.clear()
        if self.meta.get("_source_format") == "video":
            self.meta = {"processing_templates": self.meta.get("processing_templates", {})}
        self.meta["processing_history"] = []

        meta_json = file_metas[0] if file_metas else {}
        for panel_key in self.meta_aliases.keys():
            val = self.resolve_meta_value(meta_json, panel_key)
            if val is not None:
                self.meta[panel_key] = val
    
        self.meta["total_frames"] = total_frames
        self.meta["source_files"] = sel_paths
        set_session_name(name_from_path(sel_paths[0]))
        self.edit_session_name.setText(get_session_name())
        # Derive real_fps generically
        real_fps = self.resolve_meta_value(self.meta, "real_fps")
        frame_rate = self.resolve_meta_value(self.meta, "frame_rate")
        x_pixels = self.resolve_meta_value(self.meta, "x_pixels")
        y_pixels = self.resolve_meta_value(self.meta, "y_pixels")

        if real_fps is None:
            try:
                if frame_rate is not None and y_pixels not in (None, 0):
                    self.meta["real_fps"] = float(frame_rate) / float(y_pixels)
                elif frame_time is not None:
                    self.meta["real_fps"] = 1000.0 / float(frame_time)
                else:
                    fps_alias = self.resolve_meta_value(self.meta, "real_fps")
                    if fps_alias is not None:
                        self.meta["real_fps"] = float(fps_alias)
            except Exception:
                pass
    
        # ------------------------------------------------------------
        # Normalize Z: each frame starts from zero
        # ------------------------------------------------------------
        stack = new_stack.astype(np.float32).copy()

        zmax_list = []
        is_asd_stack = bool(file_metas) and all(
            meta.get("_source_format") == "asd" or meta.get("asd_z_offset_corrected")
            for meta in file_metas
        )
        if is_asd_stack:
            finite_stack = np.isfinite(stack)
            if finite_stack.any():
                stack[finite_stack] -= np.min(stack[finite_stack])

        for i in range(stack.shape[0]):
            frame = stack[i]
            finite = np.isfinite(frame)
            if finite.any():
                if not is_asd_stack:
                    fmin = np.min(frame[finite])
                    frame[finite] -= fmin           # Preserve existing per-frame normalization.
                fmax = np.max(frame[finite])        # altura real del frame
                zmax_list.append(fmax)
            stack[i] = frame

        self.original_stack = stack
        self.current_stack = stack.copy()

        # ------------------------------------------------------------
        # Global Zmax of the stack
        # ------------------------------------------------------------
        if zmax_list:
            finite_stack = stack[np.isfinite(stack)]
            zmin_global = float(np.min(finite_stack)) if finite_stack.size else 0.0
            zmax_global = float(np.max(finite_stack) - zmin_global) if finite_stack.size else 0.0
            self.meta["z_display_min_nm"] = 0.0
            self.meta["z_display_max_nm"] = zmax_global
            self.meta["z_max_height_nm"] = zmax_global
            if is_asd_stack:
                self.meta["z_scale_min_nm"] = 0.0
                self.meta["z_scale_max_nm"] = zmax_global

        # ------------------------------------------------------------
        # Grayscale Z max field: shows the value actually applied
        # ------------------------------------------------------------
        if zmax_list:
            grayscale_auto = float(np.median(zmax_list))
            self.meta["z_auto_display_max_nm"] = grayscale_auto

            self.z_grayscale_max_input.blockSignals(True)
            self.z_grayscale_max_input.setText(f"{zmax_global:.6g}")
            self.z_grayscale_max_input.blockSignals(False)


    
        self.spin_frame.setMaximum(len(self.current_stack) - 1)
        self.slider_time.setMaximum(len(self.current_stack) - 1)
        self.spin_frame.setValue(0)
        self.slider_time.setValue(0)
    
        self.update_preview()
        self.update_metadata_panel()
    
        self.status_label.setText(
            f"Loaded {total_frames} frames from {len(sel_paths)} selected files"
        )
    def _on_toggle_mixed_sizes(self, checked):
        """
        If mixed sizes are allowed:
        - Disable multiple selection
        - Only allow SingleSelection
        If NOT:
        - Revert to ExtendedSelection
        """
        if checked:
            self.list_files.setSelectionMode(QListWidget.SingleSelection)
            self.status_label.setText("Modo tamaños mixtos: selección múltiple desactivada")
        else:
            self.list_files.setSelectionMode(QListWidget.ExtendedSelection)
            self.status_label.setText("Modo estricto: selección múltiple activada")

    # -------------------------
    # Histogram preview sliders
    # -------------------------
    def _set_grayscale_z_max_text(self):
        value = self.meta.get("z_display_max_nm")
        self.z_grayscale_max_input.blockSignals(True)
        self.z_grayscale_max_input.setText(f"{float(value):.6g}" if value is not None else "")
        self.z_grayscale_max_input.blockSignals(False)

    def _auto_scale_z_range(self):
        """Set Z min to 0 and adjust Z max to maintain the range."""
        z_min = self.meta.get("z_display_min_nm", 0.0)
        z_max = self.meta.get("z_display_max_nm", 1.0)
        
        if z_min >= 0:
            self.status_label.setText("Z min is already non-negative, no scaling needed.")
            return
        
        # Calculate the adjustment needed
        adjustment = -z_min
        
        # Apply adjustment
        self.meta["z_display_min_nm"] = 0.0
        self.meta["z_display_max_nm"] = z_max + adjustment
        
        # Update the display
        self._set_grayscale_z_max_text()
        self.update_preview()
        self.update_metadata_panel()
        self.status_label.setText(f"Auto-scaled: Z min set to 0, Z max adjusted to {self.meta['z_display_max_nm']:.6g}")

    def _update_grayscale_z_max(self):
        text = self.z_grayscale_max_input.text().strip()
        if not text:
            automatic_max = self.meta.get("z_auto_display_max_nm")
            if automatic_max is not None:
                self.meta["z_display_max_nm"] = automatic_max
                self._set_grayscale_z_max_text()
            self.update_preview()
            return
        try:
            value = float(text)
            if not np.isfinite(value) or value <= 0:
                raise ValueError
        except ValueError:
            unit = "a.u." if self.meta.get("video_intensity_only") else "nm"
            self.status_label.setText(f"Grayscale max must be a positive number in {unit}")
            self._set_grayscale_z_max_text()
            return
        self.meta["z_display_max_nm"] = value
        self.update_preview()
        self.update_metadata_panel()

    def on_histogram_slider_changed(self, _val=None):
        base = self.current_stack if self.current_stack is not None else self.original_stack
        if base is None:
            return
        lo_pct = self.slider_lower.value()
        hi_pct = self.slider_upper.value()
        if hi_pct <= lo_pct:
            self.status_label.setText("Histogram upper must be > lower")
            return
        try:
            lo = np.percentile(base, lo_pct)
            hi = np.percentile(base, hi_pct)
            preview_stack = np.clip(base, lo, hi).astype(np.float32)
            self.processed_stack = preview_stack
            self._pending_history = [f"Histogram clipping: {lo_pct}% - {hi_pct}%"]
            idx = max(0, min(self.current_frame, len(preview_stack) - 1))
            frame = preview_stack[idx]
            layout = {}
            frame_disp = self._overlay_frame(frame, idx, self._preview_target(), layout)
            layout.update(out_w=frame_disp.shape[1], out_h=frame_disp.shape[0])
            self._preview_layout = layout
            rgb_frame = np.ascontiguousarray(cv2.cvtColor(frame_disp, cv2.COLOR_BGR2RGB))
            qimg = QImage(rgb_frame.data, rgb_frame.shape[1], rgb_frame.shape[0],
                          rgb_frame.strides[0], QImage.Format_RGB888).copy()
            pix = QPixmap.fromImage(qimg)
            pix = pix.scaled(self.label_preview.width(), self.label_preview.height(), Qt.KeepAspectRatio)
            self.label_preview.setPixmap(pix)
            self._update_colorbar(frame, pix.height())
            # IMPORTANT: histogram rendering only in right panel (label_hist)
            #self._update_histogram_from_array(preview_stack)
            self.status_label.setText(f"Preview clipping: {lo_pct}% - {hi_pct}%")
        except Exception as e:
            self.status_label.setText(f"Preview error: {e}")

    def _update_histogram_from_array(self, arr):
        data = arr.flatten()
        data = data[~np.isnan(data)]
        fig = plt.figure(figsize=(3, 2), dpi=100)
        ax = fig.add_subplot(111)
        ax.hist(data, bins=128, color="#2c7fb8")
        ax.set_xlabel("Height (a.u.)")
        ax.set_ylabel("Counts")
        fig.tight_layout()
        buf = io.BytesIO()
        fig.canvas.print_png(buf)
        buf.seek(0)
        img = QImage.fromData(buf.getvalue())
        pix = QPixmap.fromImage(img)
        pix = pix.scaled(self.label_hist.width(), self.label_hist.height(), Qt.KeepAspectRatio)
        self.label_hist.setPixmap(pix)
        plt.close(fig)
    def closeEvent(self, event):
        try:
            if hasattr(self, "_thread") and self._thread is not None:
                self._thread.quit()
                self._thread.wait()
        except Exception:
            pass
        event.accept()

    # -------------------------
    # Full processing (background)
    # -------------------------
    def apply_filters(self):
        if self.original_stack is None:
            self.status_label.setText("No stack loaded.")
            return

        stack = (self.current_stack if self.current_stack is not None else self.original_stack).copy().astype(np.float64)

        level_method = self.combo_simple_leveling.currentText()
        flat_method = self.combo_simple_flatten.currentText()

        # Apply filters frame‑by‑frame
        for i in range(stack.shape[0]):
            frame = stack[i]

            # LEVELING
            if level_method == "Plane":
                frame = remove_plane(frame)
            elif level_method == "Line":
                frame = row_median_align(frame)

            # FLATTEN
            flat_method = self.combo_flatten.currentText()
            if flat_method == "Histogram":
                low = self.slider_lower.value()
                high = self.slider_upper.value()
                if high <= low:
                    self.status_label.setText("Histogram upper must be > lower")
                    return
                low_value, high_value = np.percentile(frame, [low, high])
                frame = np.clip(frame, low_value, high_value)
            elif flat_method == "Polynomial":
                frame = polynomial_flatten(frame, order=2)
            stack[i] = frame

        self.processed_stack = stack.astype(np.float32)
        self._pending_history = [
            f"Basic filters applied: level={level_method}, flatten={flat_method}"
        ]
        self.update_preview()
        self._recompute_grayscale_max(self.processed_stack)
        val = self.meta.get("z_max_height_nm", None)
        if val is not None:
            self.z_grayscale_max_input.setText(f"{val:.6g}")
            self.meta["z_display_max_nm"] = val
            self.update_preview()
        self.status_label.setText("Basic filters applied using PlayNano filters.py.")

    def _after_basic_filters(self, basic_stack):
        if basic_stack is None or not isinstance(basic_stack, np.ndarray):
            self.status_label.setText("Basic filter error: invalid stack")
            return

        self.processed_stack = basic_stack
        self.current_frame = 0
        self.update_preview()
        self.populate_list()

    def accept_preview(self):
        if self.processed_stack is None:
            self.status_label.setText("No processed stack to accept.")
            return

        self.current_stack = self.processed_stack.copy()
        for operation in self._pending_history:
            self.meta.setdefault("processing_history", []).append(operation)
            self.list_history.addItem(operation)
        self.processed_stack = None
        self._lines_undo.clear()
        # Keep Z range metadata in sync with the accepted stack (sent to MoviTrack/drift)
        self._recompute_grayscale_max(self.current_stack)
        self.update_preview()
        self.status_label.setText("Preview accepted. Current stack updated.")
    
    def restart_editing(self):
        if self.original_stack is None:
            self.status_label.setText("No original stack loaded.")
            return

        self.current_stack = self.original_stack.copy()
        self.processed_stack = None
        self._lines_undo.clear()
        self.update_preview()
        self._recompute_grayscale_max(self.current_stack)
        self.meta["processing_history"] = []
        self.list_history.clear()
        self.status_label.setText("Editing restarted. Current stack reset.")

    def _clear_history(self):
        self.meta["processing_history"] = []
        self.list_history.clear()

    def _on_processing_finished(self, stack):
        self.processed_stack = stack
        self.progress.setVisible(False)
        self.populate_list()
        self.update_preview()
        #self.update_histogram()
        self.update_metadata_panel()
        self.status_label.setText("Filters applied")
    def _update_smooth_controls(self, *_):
        method = self.combo_smooth.currentText()
        # spin_smooth_sigma is used for all methods now
        # For Gaussian: sigma value
        # For Kernel: kernel size (integer)
        # For Median: kernel size (integer)
        self.spin_smooth_sigma.setEnabled(method in ("Gaussian smooth", "Kernel (mean) smooth", "Median filter"))

    def apply_advanced_pipeline(self, base_stack):
        """Apply leveling pipeline: simple leveling always, advanced leveling if checkbox is checked, ML leveling if checked."""
        if base_stack is None:
            self.status_label.setText("No stack loaded.")
            return

        stack = base_stack.copy().astype(np.float64)
        
        # Get simple leveling option
        simple_level = self.combo_simple_leveling.currentText()
        use_advanced = hasattr(self, 'chk_use_advanced_leveling') and self.chk_use_advanced_leveling.isChecked()
        use_ml_leveling = hasattr(self, 'chk_use_ml_leveling') and self.chk_use_ml_leveling.isChecked()
        
        # Check if we should use ML leveling (takes precedence)
        if use_ml_leveling and AFMLEVEL_AVAILABLE:
            try:
                # Check minimum size for ML model (128x128 minimum)
                min_height = 128
                min_width = 128
                if stack.shape[1] < min_height or stack.shape[2] < min_width:
                    raise ValueError(
                        f"ML leveling model requires images >= {min_height}x{min_width} pixels. "
                        f"Current: {stack.shape[1]}x{stack.shape[2]}"
                    )
                
                method = self.combo_ml_leveling_method.currentText()
                threshold = self.spin_ml_leveling_threshold.value()
                min_size = self.spin_ml_leveling_min_size.value()
                device = self.combo_ml_leveling_device.currentText()
                if device == "auto":
                    device = None
                
                # Apply ML leveling to entire stack
                stack = level_ml_mask(
                    stack,
                    method=method,
                    threshold=threshold,
                    min_size=min_size,
                    device=device
                )
                
                # Apply zero median if requested
                zero_median = hasattr(self, 'chk_zero_median') and self.chk_zero_median.isChecked()
                if zero_median:
                    for i in range(len(stack)):
                        stack[i] = subtract_median(stack[i])
                
                self.processed_stack = stack.astype(np.float32)
                self._pending_history = [
                    f"ML Leveling: method={method}, threshold={threshold}, min_size={min_size}, "
                    f"device={device}, zero_median={zero_median}"
                ]
                self.update_preview()
                self._recompute_grayscale_max(self.processed_stack)
                self.status_label.setText("ML Leveling applied.")
                return  # Exit early, ML leveling replaces other leveling
                
            except Exception as e:
                print(f"ML leveling failed: {e}")
                self.status_label.setText(f"ML leveling failed: {str(e)[:60]}... Using standard leveling.")
                # Continue with standard leveling
        
        # Standard leveling (simple + advanced)
        for index, frame in enumerate(stack):
            # Always apply simple leveling
            if simple_level == "Plane":
                frame = plane_fit_subtract(frame, order=1, robust=True, iters=2)
            elif simple_level == "Line":
                frame = line_level(frame, method="median", fit="offset")
            
            # Apply advanced leveling only if checkbox is checked
            if use_advanced and AFMLEVEL_AVAILABLE:
                try:
                    method = self.combo_level_method.currentText()
                    polyx = self.spin_afmlevel_polyx.value()
                    polyy = self.spin_afmlevel_polyy.value()
                    zero_median = hasattr(self, 'chk_zero_median') and self.chk_zero_median.isChecked()
                    
                    frame = apply_level(
                        frame,
                        polyx=polyx,
                        polyy=polyy,
                        method=method
                    )
                    
                    # Apply zero median if requested
                    if zero_median:
                        frame = subtract_median(frame)
                except Exception as e:
                    print(f"afmlevel pipeline failed: {e}")
                    self.status_label.setText("afmlevel failed, using simple leveling only.")
            
            stack[index] = frame

        self.processed_stack = stack.astype(np.float32)
        self._pending_history = [
            f"Advanced leveling: simple={simple_level}, advanced={use_advanced}"
        ]
        if use_advanced:
            self._pending_history[0] += f" (method={self.combo_level_method.currentText()}, "
            self._pending_history[0] += f"polyx={self.spin_afmlevel_polyx.value()}, "
            self._pending_history[0] += f"polyy={self.spin_afmlevel_polyy.value()}, "
            self._pending_history[0] += f"zero_median={hasattr(self, 'chk_zero_median') and self.chk_zero_median.isChecked()})"
        
        self.update_preview()
        self._recompute_grayscale_max(self.processed_stack)
        self.status_label.setText("Leveling applied.")

    def apply_smoothing_pipeline(self, base_stack):
        """Apply only smoothing and denoising filters from Advanced Smoothing group."""
        if base_stack is None:
            self.status_label.setText("No stack loaded.")
            return

        stack = base_stack.copy().astype(np.float64)

        smooth_method = self.combo_smooth.currentText()
        
        for index, frame in enumerate(stack):
            # Apply despike first if checked
            if self.chk_despike.isChecked():
                frame, mask_pix, mask_line = despike_outliers(
                    frame,
                    k_sigma=float(self.spin_despike_sigma.value()),
                    neigh=self.spin_despike_neighborhood.value(),
                )

            # Apply smoothing based on method
            if smooth_method == "Median filter":
                frame = median_filter(frame, size=int(self.spin_smooth_sigma.value()))
            elif smooth_method in ("Gaussian smooth", "Kernel (mean) smooth"):
                # For Gaussian: sigma
                # For Kernel: size (convert to int)
                param = self.spin_smooth_sigma.value()
                if smooth_method == "Kernel (mean) smooth":
                    param = int(param)
                frame = smooth_filter(
                    frame, smooth_method, sigma=param, size=param, polyorder=2,
                )
            
            stack[index] = frame

        self.processed_stack = stack.astype(np.float32)
        self._pending_history = [
            f"Smoothing and denoising: smooth={smooth_method} "
            f"(param={int(self.spin_smooth_sigma.value()) if smooth_method != 'Gaussian smooth' else self.spin_smooth_sigma.value()}), "
            f"despike={self.chk_despike.isChecked()} (sigma {self.spin_despike_sigma.value()}, "
            f"radius {self.spin_despike_neighborhood.value()})"
        ]
        self.update_preview()
        self._recompute_grayscale_max(self.processed_stack)
        self.status_label.setText("Smoothing and denoising applied.")

    def _stack_op(self, func, label):
        """Run func(frame) on every frame."""
        base = self._flatten_base_stack()
        if base is None:
            self.status_label.setText("No stack loaded.")
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            out = np.array([func(f) for f in base], dtype=np.float32)
        finally:
            QApplication.restoreOverrideCursor()
        self.processed_stack = out
        self._pending_history = [f"{label} applied"]
        self.update_preview()
        self.status_label.setText(f"{label} applied.")

    def _flatten_base_stack(self):
        # Use processed_stack if available (for chaining operations like leveling -> flattening)
        return self.processed_stack if self.processed_stack is not None else self.current_stack

    def advanced_flatten(self, frame):
        """Apply flattening using ML models if configured."""
        frame = np.asarray(frame, dtype=np.float64)
        
        # Always apply simple flatten
        simple_flatten = self.combo_simple_flatten.currentText()
        if simple_flatten == "Histogram":
            frame = np.clip(frame, np.nanmin(frame), np.nanmax(frame))
        elif simple_flatten == "Polynomial":
            frame = polynomial_flatten(frame, order=2)
        
        # Apply ML background flattening if checked
        use_ml_bg = hasattr(self, 'chk_use_ml_background') and self.chk_use_ml_background.isChecked()
        if use_ml_bg and AFMLEVEL_AVAILABLE:
            try:
                device = self.combo_ml_device.currentText()
                if device == "auto":
                    device = None
                line_order = self.spin_ml_bg_line_order.value()
                
                frame = level_ml_bg(
                    frame,
                    line_order=line_order,
                    background=False,
                    zero_median=False,
                    device=device
                )
            except Exception as e:
                print(f"ML background flattening failed: {e}")
                self.status_label.setText("ML background failed, using simple flattening only.")
        
        # Apply zero median if requested
        if hasattr(self, 'chk_zero_median_flatten') and self.chk_zero_median_flatten.isChecked():
            frame = subtract_median(frame)
        
        return frame.astype(np.float32)

    def _apply_advanced_flatten(self):
        """Apply flattening using afmlevel ML models."""
        base = self._flatten_base_stack()
        if base is None:
            self.status_label.setText("No stack loaded.")
            return
        
        stack = base.copy().astype(np.float64)
        
        # Always apply simple flatten
        simple_flatten = self.combo_simple_flatten.currentText()
        if simple_flatten == "Histogram":
            stack = np.clip(stack, np.nanmin(stack), np.nanmax(stack))
        elif simple_flatten == "Polynomial":
            for i in range(len(stack)):
                stack[i] = polynomial_flatten(stack[i], order=2)
        
        # Apply ML background flattening if checked
        use_ml_bg = hasattr(self, 'chk_use_ml_background') and self.chk_use_ml_background.isChecked()
        ml_bg_success = False
        line_order = None
        device = None
        flatten_model = None
        
        if use_ml_bg and AFMLEVEL_AVAILABLE:
            # Get selected model
            flatten_model = hasattr(self, 'combo_flatten_model') and self.combo_flatten_model.currentText() or "bg-unet"
            
            try:
                # Check minimum size for ML model (128x128 minimum)
                min_height = 128
                min_width = 128
                if stack.shape[1] < min_height or stack.shape[2] < min_width:
                    raise ValueError(
                        f"ML model requires images >= {min_height}x{min_width} pixels. "
                        f"Current: {stack.shape[1]}x{stack.shape[2]}"
                    )
                
                device = self.combo_ml_device.currentText()
                if device == "auto":
                    device = None
                line_order = self.spin_ml_bg_line_order.value()
                
                # Apply ML background leveling
                stack = level_ml_bg(
                    stack,
                    line_order=line_order,
                    background=False,  # Return levelled image
                    zero_median=False,  # We handle this separately below
                    device=device
                )
                ml_bg_success = True
            except Exception as e:
                print(f"ML flattening failed: {e}")
                self.status_label.setText(f"ML flattening failed: {str(e)[:60]}... Using simple flattening only.")
        
        # Generate ML mask if checked
        use_ml_mask = hasattr(self, 'chk_use_ml_mask') and self.chk_use_ml_mask.isChecked()
        ml_mask_success = False
        threshold = None
        min_size = None
        
        if use_ml_mask and AFMLEVEL_AVAILABLE:
            try:
                # Check minimum size for ML model (128x128 minimum)
                min_height = 128
                min_width = 128
                if stack.shape[1] < min_height or stack.shape[2] < min_width:
                    raise ValueError(
                        f"ML mask model requires images >= {min_height}x{min_width} pixels. "
                        f"Current: {stack.shape[1]}x{stack.shape[2]}"
                    )
                
                device = self.combo_ml_device.currentText()
                if device == "auto":
                    device = None
                threshold = self.spin_ml_mask_threshold.value()
                min_size = self.spin_ml_mask_min_size.value()
                
                # Generate mask (1=background, 0=feature)
                mask = ml_mask(
                    stack,
                    threshold=threshold,
                    polyx=1,
                    polyy=1,
                    min_size=min_size,
                    device=device
                )
                # Store mask for potential use elsewhere
                self._ml_mask = mask
                self.status_label.setText("ML mask generated.")
                ml_mask_success = True
            except Exception as e:
                print(f"ML mask generation failed: {e}")
                self.status_label.setText(f"ML mask failed: {str(e)[:60]}...")
        
        # Apply zero median if requested
        if hasattr(self, 'chk_zero_median_flatten') and self.chk_zero_median_flatten.isChecked():
            for i in range(len(stack)):
                stack[i] = subtract_median(stack[i])
        
        # Store the flattened stack
        self._flattened_stack = stack.astype(np.float32)
        
        # Check if we should show the mask
        show_mask = hasattr(self, 'chk_show_ml_mask') and self.chk_show_ml_mask.isChecked()
        
        if show_mask and use_ml_mask and hasattr(self, '_ml_mask') and self._ml_mask is not None:
            # Show the mask
            self.processed_stack = self._ml_mask.astype(np.float32)
            self._pending_history = ["Showing ML mask"]
        else:
            # Show the flattened stack
            self.processed_stack = self._flattened_stack
            self._pending_history = ["Advanced flatten (ML) applied"]
            flatten_model = hasattr(self, 'combo_flatten_model') and self.combo_flatten_model.currentText() or "bg-unet"
            if use_ml_bg and ml_bg_success:
                self._pending_history[0] += f" (model={flatten_model}, line_order={line_order}, device={device})"
            if use_ml_mask and ml_mask_success:
                self._pending_history[0] += f" (ML mask, threshold={threshold}, min_size={min_size})"
        
        self._recompute_grayscale_max(self.processed_stack)
        self.update_preview()
        self.status_label.setText("Advanced flatten (ML) applied." if not show_mask else "Showing ML mask.")

    def _apply_fft_clean(self):
        self._stack_op(self.fft_clean, "FFT artifact removal")
    
    def fft_clean(self, frame):
        """FFT artifact removal using original masked_fft_clean."""
        return masked_fft_clean(frame, None, grow=self.spin_flat_grow.value())
    
    # ============================================================
    # ML TOOLS FUNCTIONS
    # ============================================================
    
    def _apply_ml_edges(self):
        """Apply ML edge detection."""
        base = self._flatten_base_stack()
        if base is None:
            self.status_label.setText("No stack loaded.")
            return
        
        stack = base.copy().astype(np.float64)
        
        try:
            device = self.combo_ml_edges_device.currentText()
            if device == "auto":
                device = None
            
            # Apply ML edge detection
            edges = ml_edges(stack, device=device)
            
            # Store edges for visualization
            self._ml_edges = edges
            self.processed_stack = edges.astype(np.float32)
            self._pending_history = [f"ML edge detection applied (device={device})"]
            self._recompute_grayscale_max(self.processed_stack)
            self.update_preview()
            self.status_label.setText("ML edge detection applied.")
        except Exception as e:
            print(f"ML edge detection failed: {e}")
            self.status_label.setText(f"ML edge detection failed: {e}")
    
    def _apply_dilation(self):
        """Apply morphological dilation to mask."""
        if not hasattr(self, '_ml_mask') or self._ml_mask is None:
            self.status_label.setText("No ML mask available. Generate mask first.")
            return
        
        try:
            # Apply dilation to the stored mask
            self._ml_mask = dilation(self._ml_mask)
            self.status_label.setText("Dilation applied to ML mask.")
        except Exception as e:
            print(f"Dilation failed: {e}")
            self.status_label.setText(f"Dilation failed: {e}")
    
    def _apply_erosion(self):
        """Apply morphological erosion to mask."""
        if not hasattr(self, '_ml_mask') or self._ml_mask is None:
            self.status_label.setText("No ML mask available. Generate mask first.")
            return
        
        try:
            self._ml_mask = erosion(self._ml_mask)
            self.status_label.setText("Erosion applied to ML mask.")
        except Exception as e:
            print(f"Erosion failed: {e}")
            self.status_label.setText(f"Erosion failed: {e}")
    
    def _apply_remove_holes(self):
        """Remove small holes from mask."""
        if not hasattr(self, '_ml_mask') or self._ml_mask is None:
            self.status_label.setText("No ML mask available. Generate mask first.")
            return
        
        try:
            self._ml_mask = remove_small_holes(self._ml_mask)
            self.status_label.setText("Small holes removed from ML mask.")
        except Exception as e:
            print(f"Remove holes failed: {e}")
            self.status_label.setText(f"Remove holes failed: {e}")
    
    def _apply_remove_objects(self):
        """Remove small objects from mask."""
        if not hasattr(self, '_ml_mask') or self._ml_mask is None:
            self.status_label.setText("No ML mask available. Generate mask first.")
            return
        
        try:
            self._ml_mask = remove_small_objects(self._ml_mask)
            self.status_label.setText("Small objects removed from ML mask.")
        except Exception as e:
            print(f"Remove objects failed: {e}")
            self.status_label.setText(f"Remove objects failed: {e}")
    
    def _show_ml_mask(self):
        """Show the generated ML mask."""
        if not hasattr(self, '_ml_mask') or self._ml_mask is None:
            self.status_label.setText("No ML mask available. Generate mask first.")
            return
        
        try:
            # Display the mask as a binary image
            self.processed_stack = self._ml_mask.astype(np.float32)
            self._pending_history = ["Showing ML mask"]
            self._recompute_grayscale_max(self.processed_stack)
            self.update_preview()
            self.status_label.setText("Showing ML mask.")
        except Exception as e:
            print(f"Show mask failed: {e}")
            self.status_label.setText(f"Show mask failed: {e}")
    
    def _set_hf_token(self):
        """Set Hugging Face token to suppress rate limit warning."""
        token = self.input_hf_token.text().strip()
        if token:
            # Set environment variable
            os.environ["HF_TOKEN"] = token
            # Also login via huggingface_hub if available
            if HF_HUB_AVAILABLE:
                try:
                    huggingface_hub.login(token=token)
                except Exception as e:
                    print(f"HF login warning: {e}")
            # Save token to metadata
            self.meta["hf_token"] = token
            self.status_label.setText("HF token set successfully.")
        else:
            # Clear token if empty
            os.environ.pop("HF_TOKEN", None)
            self.meta.pop("hf_token", None)
            self.status_label.setText("HF token cleared.")
    
    def _export_ml_mask(self):
        """Export the generated ML mask."""
        if not hasattr(self, '_ml_mask') or self._ml_mask is None:
            self.status_label.setText("No ML mask available. Generate mask first.")
            return
        
        try:
            # For now, just show a message - full export implementation needed
            self.status_label.setText("ML mask export functionality to be implemented.")
        except Exception as e:
            print(f"Export mask failed: {e}")
            self.status_label.setText(f"Export mask failed: {e}")
    
    def _update_mask_preview(self):
        """Update preview to show/hide ML mask based on checkbox."""
        if not hasattr(self, 'chk_show_ml_mask') or not self.chk_show_ml_mask.isChecked():
            # If unchecked or mask not available, revert to normal preview
            if hasattr(self, '_ml_mask') and self._ml_mask is not None:
                # We have a mask, show the original stack
                if hasattr(self, '_original_preview_stack'):
                    self.processed_stack = self._original_preview_stack.copy()
                    self._pending_history = ["Flattening preview (mask hidden)"]
                    self.update_preview()
            return
        
        # Show ML mask if available
        if hasattr(self, '_ml_mask') and self._ml_mask is not None:
            # Store current stack as original preview
            if hasattr(self, 'processed_stack') and self.processed_stack is not None:
                self._original_preview_stack = self.processed_stack.copy()
            
            # Show mask
            self.processed_stack = self._ml_mask.astype(np.float32)
            self._pending_history = ["Showing ML mask"]
            self.update_preview()
            self.status_label.setText("Showing ML mask.")

    def _recompute_grayscale_max(self, stack):
        
        if stack is None or not isinstance(stack, np.ndarray):
            return

        # Zmax per frame
        zmax_list = []
        for frame in stack:
            finite = np.isfinite(frame)
            if finite.any():
                zmax_list.append(np.max(frame[finite]))

        if not zmax_list:
            return

        # Current value used as auto-grayscale
        grayscale_auto = float(np.median(zmax_list))

        # New: global median of the stack
        finite_all = np.isfinite(stack)
        if finite_all.any():
            median_height = float(np.median(stack[finite_all]))
        else:
            median_height = 0.0

        # New: global maximum of the stack
        max_height = float(np.max(stack[finite_all])) if finite_all.any() else 0.0

        # Save in metadata
        self.meta["z_auto_display_max_nm"] = grayscale_auto
        self.meta["z_median_height_nm"] = median_height
        self.meta["z_max_height_nm"] = max_height

        # The displayed range must always match what the field shows
        stack_min = float(np.min(stack[finite_all])) if finite_all.any() else 0.0
        self.meta["z_display_min_nm"] = stack_min
        self.meta["z_display_max_nm"] = max_height
        
        # Auto-scale if Z min is negative
        if stack_min < 0:
            self._auto_scale_z_range()
            # Update max_height to the adjusted value
            max_height = self.meta["z_display_max_nm"]

        # Update the menu field with the applied value
        self.z_grayscale_max_input.blockSignals(True)
        self.z_grayscale_max_input.setText(f"{max_height:.6g}")
        self.z_grayscale_max_input.blockSignals(False)
    
    def _set_grayscale_to_median(self):
        val = self.meta.get("z_median_height_nm", None)
        if val is not None:
            self.z_grayscale_max_input.setText(f"{val:.6g}")
            self.meta["z_display_max_nm"] = val
            self.update_preview()

    def _set_grayscale_to_max(self):
        val = self.meta.get("z_max_height_nm", None)
        if val is not None:
            self.z_grayscale_max_input.setText(f"{val:.6g}")
            self.meta["z_display_max_nm"] = val
            self.update_preview()
    
    # -------------------------
    # Overlay and preview helpers
    # -------------------------
    # Saved videos/frames are rendered inside this box so overlays stay sharp
    SAVE_TARGET = (1024, 1024)

    def _preview_target(self):
        return max(1, self.label_preview.width()), max(1, self.label_preview.height())

    def _overlay_frame(self, frame, idx, target_size=None, layout_out=None):
        return annotate_frame(
            frame, idx, self.meta,
            show_timestamp=self.checkbox_overlay.isChecked(),
            show_frame_number=self.checkbox_overlay_frame.isChecked(),
            text_size=self.combo_overlay_text_size.currentText(),
            text_color=self.combo_overlay_text_color.currentText(),
            show_scale_bar=self.checkbox_scale_bar.isChecked(),
            scale_bar_color=self.combo_scale_bar_color.currentText(),
            color_palette=self.combo_color_palette.currentText(),
            target_size=target_size,
            layout_out=layout_out,
            speed_factor=self.speed_multiplier,
        )

    def update_preview(self):
        """
        Show the current frame using frame_to_qimage_safe.
        Call this function after updating self.current_frame,
        self.processed_stack or self.original_stack.
        """
        base = self.processed_stack if self.processed_stack is not None else self.current_stack
        if base is None:
            self.label_preview.clear()
            self.label_colorbar.clear()
            return

        idx = max(0, min(self.current_frame, len(base) - 1))
        first = self.list_files.item(0)
        first_data = first.data(Qt.UserRole) if first else None
        if (isinstance(first_data, (tuple, list)) and len(first_data) == 2
                and first_data[0] == "video_frame"):
            for widget in (self.spin_frame, self.slider_time, self.list_files):
                previous = widget.blockSignals(True)
                if widget is self.list_files:
                    widget.setCurrentRow(idx)
                else:
                    widget.setValue(idx)
                widget.blockSignals(previous)
        frame = base[idx]

        # If applying overlays, work on a copy and do not modify the original 'frame'
        layout = {}
        frame_disp = self._overlay_frame(frame, idx, self._preview_target(), layout)
        layout.update(out_w=frame_disp.shape[1], out_h=frame_disp.shape[0])
        self._preview_layout = layout

        rgb_frame = np.ascontiguousarray(cv2.cvtColor(frame_disp, cv2.COLOR_BGR2RGB))
        qimg = QImage(rgb_frame.data, rgb_frame.shape[1], rgb_frame.shape[0],
                      rgb_frame.strides[0], QImage.Format_RGB888).copy()
        pix = QPixmap.fromImage(qimg)
        pix = pix.scaled(self.label_preview.width(), self.label_preview.height(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.label_preview.setPixmap(pix)
        self._update_colorbar(frame, pix.height())

    # -------------------------
    # Remove lines tool
    # -------------------------
    def _on_pick_lines_toggled(self, on):
        self._line_points = []
        self.label_preview.setCursor(Qt.CrossCursor if on else Qt.ArrowCursor)
        if on:
            self.status_label.setText("Remove lines: click the first and last bad line on the preview.")

    def eventFilter(self, obj, event):
        if obj is self.label_preview and event.type() == QEvent.MouseButtonPress:
            if event.button() == Qt.RightButton:
                self._pick_line_at(event.position(), apply_on_second=True)
                return True
            if self.btn_pick_lines.isChecked() and event.button() == Qt.LeftButton:
                self._pick_line_at(event.position())
                return True
        return super().eventFilter(obj, event)

    def _pick_line_at(self, pos, apply_on_second=False):
        pix = self.label_preview.pixmap()
        lay = self._preview_layout
        if pix is None or pix.isNull() or not lay:
            return
        off_x = (self.label_preview.width() - pix.width()) / 2
        off_y = (self.label_preview.height() - pix.height()) / 2
        s = pix.width() / lay["out_w"]
        oy = (pos.y() - off_y) / s - lay["img_y"]
        if not 0 <= oy < lay["img_h"]:
            self.status_label.setText("Click inside the image area.")
            return
        row = int(oy / lay["img_h"] * lay["native_h"])
        row = max(0, min(lay["native_h"] - 1, row))
        if len(self._line_points) >= 2:
            self._line_points = []
        self._line_points.append(row)
        if len(self._line_points) == 1:
            self.status_label.setText(f"Line {row} selected. Click the second point.")
        else:
            a, b = sorted(self._line_points)
            if apply_on_second:
                self._apply_remove_lines()
            else:
                self.status_label.setText(f"Lines {a}-{b} selected.")
                self._apply_remove_lines()

    def _undo_remove_lines(self):
        if not self._lines_undo:
            self.status_label.setText("Nothing to undo.")
            return
        owner, result, previous, previous_history, msg = self._lines_undo.pop()
        if owner is not self.current_stack or result is not self.processed_stack:
            self._lines_undo.clear()
            self.status_label.setText("Nothing to undo.")
            return
        self.processed_stack = previous
        self._pending_history = previous_history
        self.update_preview()
        self.status_label.setText(f"Undone: {msg}")

    def _apply_remove_lines(self):
        base = self.processed_stack if self.processed_stack is not None else self.current_stack
        if base is None:
            self.status_label.setText("No stack loaded.")
            self._line_points = []
            return
        if not self._line_points:
            self.status_label.setText("Pick one or two points first.")
            return
        y_a = self._line_points[0]
        y_b = self._line_points[-1]
        stack = np.array(base, dtype=np.float32, copy=True)
        frames = range(stack.shape[0]) if self.chk_lines_all_frames.isChecked() \
            else [max(0, min(self.current_frame, stack.shape[0] - 1))]
        for i in frames:
            stack[i] = remove_lines(stack[i], y_a, y_b)
        a, b = sorted((y_a, y_b))
        msg = f"Remove lines {a}-{b} ({'all frames' if len(frames) > 1 else 'frame ' + str(frames[0])})"
        previous_history = list(self._pending_history)
        self._lines_undo.append((self.current_stack, stack, self.processed_stack, previous_history, msg))
        del self._lines_undo[:-10]
        self.processed_stack = stack
        self._pending_history = previous_history + [msg]
        self.update_preview()
        self.status_label.setText(msg + " applied. Accept preview to keep it.")
        self._line_points = []

    def _update_colorbar(self, frame, height):
        """Draw a vertical colorbar (max on top, min at bottom) in nm."""
        try:
            low, high = get_display_range(frame, self.meta)
            h = max(60, int(height))
            ramp = np.linspace(255, 0, h).astype(np.uint8).reshape(h, 1)
            ramp = np.repeat(ramp, 20, axis=1)
            palette = COLOR_PALETTES.get(self.combo_color_palette.currentText())
            bgr = cv2.cvtColor(ramp, cv2.COLOR_GRAY2BGR) if palette is None else cv2.applyColorMap(ramp, palette)
            # Transparent background (RGBA); ramp opaque, labels and border white
            canvas = np.zeros((h, 90, 4), np.uint8)
            canvas[:, 2:22, :3] = bgr
            canvas[:, 2:22, 3] = 255
            font = cv2.FONT_HERSHEY_SIMPLEX
            white = (255, 255, 255, 255)
            cv2.rectangle(canvas, (2, 0), (21, h - 1), white, 1)
            for text, y in ((f"{high:.4g} nm", 12), (f"{low:.4g} nm", h - 4)):
                cv2.putText(canvas, text, (25, y), font, 0.38, white, 1, cv2.LINE_AA)
            rgba = np.ascontiguousarray(canvas[:, :, [2, 1, 0, 3]])
            qimg = QImage(rgba.data, rgba.shape[1], rgba.shape[0], rgba.strides[0], QImage.Format_RGBA8888).copy()
            self.label_colorbar.setPixmap(QPixmap.fromImage(qimg))
        except Exception:
            self.label_colorbar.clear()

    
    # -------------------------
    # Playback
    # -------------------------
    def start_play(self):
        if self.current_stack is None:
            self.status_label.setText("No stack to play")
            return
        interval = self._playback_interval_ms()
        self._timer.start(interval)
        self.status_label.setText("Playing")

    def _base_fps(self):
        try:
            return float(self.meta.get("real_fps") or self.meta.get("frame_rate") or 10)
        except (TypeError, ValueError):
            return 10.0

    def _playback_interval_ms(self):
        return max(1, int(round(1000.0 / (self._base_fps() * self.speed_multiplier))))

    def update_speed(self):
        try:
            m = float(self.speed_input.text())
            if m <= 0:
                raise ValueError
            self.speed_multiplier = m
            if self._timer.isActive():
                self._timer.setInterval(self._playback_interval_ms())
            self.status_label.setText(f"Speed multiplier set to {m}")
        except ValueError:
            self.status_label.setText("Invalid speed multiplier")

    def stop_play(self):
        self._timer.stop()
        self.status_label.setText("Paused")

    def _advance_frame(self):
        if self.current_stack is None:
            return
        self.current_frame = (self.current_frame + 1) % len(self.current_stack)
        self.update_preview()

    def prev_frame(self):
        if self.current_stack is None:
            return
        self.current_frame = max(0, self.current_frame - 1)
        self.update_preview()

    def next_frame(self):
        if self.current_stack is None:
            return
        self.current_frame = min(len(self.current_stack) - 1, self.current_frame + 1)
        self.update_preview()

    def on_spin_frame_changed(self, val):
        self.current_frame = val
        self.update_preview()

    def on_slider_time_changed(self, val):
        self.current_frame = val
        self.update_preview()

    # -------------------------
    # Send / Save
    # -------------------------
    def send_to_drift(self):
        stack = self.current_stack if self.current_stack is not None else self.original_stack
        meta = self.meta

        if stack is None:
            self.status_label.setText("No stack to send")
            return

        if self.main_window is not None:
            self.main_window.load_afm(stack, meta)
            self.main_window.open_drift_panel()   # ← ESTA ES LA CLAVE
            self.status_label.setText("Sent stack to drift panel")
        else:
            self.status_label.setText("ERROR: main_window not assigned")
     
    def open_movitrack(self):
        if self.current_stack is None:
            self.status_label.setText("No current stack available")
            return
    
        
        self.movitrack_window = MoviTrackWindow(stack=self.current_stack, meta=self.meta)
        self.movitrack_window.show()
        
    def save_metadata_and_video(self):
        if self.current_stack is None:
            self.status_label.setText("No processed stack to save")
            return

        last_dir = self.meta.get("last_save_video_dir", "")

        # === Default filename based on first frame ===
        default_name = "video"

        # Si hay metadatos de frames, usamos el timestamp del primero
        fm = self.meta.get("frame_metadata")
        if isinstance(fm, list) and len(fm) > 0:
            ts = fm[0].get("timestamp")
            if ts is not None:
                # Limpieza del timestamp para usarlo como nombre de archivo
                safe_ts = str(ts).replace(":", "-").replace(" ", "_")
                default_name = f"{safe_ts}"

        default_name = "video"
        if get_session_name():
            default_name = default_filename("video", "")
        default_path = os.path.join(last_dir, default_name + ".avi")

        # Diálogo con nombre por defecto
        path, _ = save_dialog(
            self,
            "afm_save_video",
            "Save video",
            default_path,
            "AVI Files (*.avi);;MP4 Files (*.mp4)"
        )
        if not path:
            return

        self.meta["last_save_video_dir"] = os.path.dirname(path)

        folder = os.path.dirname(path)
        meta_path = os.path.splitext(path)[0] + "_metadata.json"

        try:
            with open(meta_path, "w") as f:
                json.dump(self.meta, f, indent=2, default=str)
        except Exception as e:
            self.status_label.setText(f"Error saving metadata: {e}")
            return

        try:
            stack = np.asarray(self.current_stack)
            H, W = self._overlay_frame(stack[0], 0, self.SAVE_TARGET).shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
            fps = self._base_fps() * self.speed_multiplier
            writer = cv2.VideoWriter(path, fourcc, float(fps), (W, H), True)
            if not writer.isOpened():
                raise OSError(f"Could not open video writer for {path}")
            for index, frame in enumerate(stack):
                writer.write(self._overlay_frame(frame, index, self.SAVE_TARGET))
            writer.release()
        except Exception as e:
            self.status_label.setText(f"Error saving video: {e}")
            return

        self.status_label.setText(f"Saved metadata and video to {path}")
        print(self.meta.get("frame_metadata"))


    def save_frame_and_metadata(self):
        """Save the frame currently shown (with overlays) as PNG plus a metadata JSON."""
        base = self.processed_stack if self.processed_stack is not None else self.current_stack
        if base is None:
            self.status_label.setText("No frame to save")
            return

        # Stop playback so the saved frame is the one on screen
        if self._timer.isActive():
            self.stop_play()

        idx = max(0, min(self.current_frame, len(base) - 1))
        last_dir = self.meta.get("last_save_video_dir", "")
        name = default_filename("frame", "") + f"_frame{idx + 1:04d}"
        path, _ = save_dialog(
            self, "afm_save_frame", "Save frame", os.path.join(last_dir, name + ".png"),
            "PNG Files (*.png);;TIFF Files (*.tif)"
        )
        if not path:
            return
        if not os.path.splitext(path)[1]:
            path += ".png"
        self.meta["last_save_video_dir"] = os.path.dirname(path)

        try:
            if not cv2.imwrite(path, self._overlay_frame(base[idx], idx, self.SAVE_TARGET)):
                raise OSError(f"Could not write {path}")
            meta_out = dict(self.meta)
            meta_out["saved_frame_index"] = idx
            fm = self.meta.get("frame_metadata")
            if isinstance(fm, list) and idx < len(fm):
                meta_out["saved_frame_metadata"] = fm[idx]
            with open(os.path.splitext(path)[0] + "_metadata.json", "w") as f:
                json.dump(meta_out, f, indent=2, default=str)
        except Exception as e:
            self.status_label.setText(f"Error saving frame: {e}")
            return
        self.status_label.setText(f"Saved frame {idx + 1} and metadata to {path}")

    def _make_metadata_frame(self, height, width):
        meta_json = json.dumps(self.meta)
        meta_bytes = meta_json.encode("utf-8")

        frame = np.zeros((height, width), dtype=np.uint8)

        # Write bytes in the first pixels
        flat = frame.ravel()
        for i, b in enumerate(meta_bytes):
            if i < flat.size:
                flat[i] = b

        return frame
    def _add_template_operation(self):
            label = self.cb_template_op.currentText()
            op, params = self.template_operations[label]

            # Dynamic parameters
            if op == "zmax":
                params = {"zmax": self.z_grayscale_max_input.text()}
            elif op == "afmlevel_level":
                params = {
                    "method": self.combo_level_method.currentText(),
                    "polyx": self.spin_afmlevel_polyx.value(),
                    "polyy": self.spin_afmlevel_polyy.value(),
                    "zero_median": hasattr(self, 'chk_zero_median') and self.chk_zero_median.isChecked()
                }
            elif op == "despike":
                params = {
                    "sigma": self.spin_despike_sigma.value(),
                    "neigh": self.spin_despike_neighborhood.value()
                }
            elif op == "smooth":
                params = {
                    "method": self.combo_smooth.currentText(),
                    "param": self.spin_smooth_sigma.value()
                }
            else:
                params = dict(params)

            self.current_template.append((op, params))
            self._refresh_template_table()

    def _refresh_template_table(self):
        self.template_table.setRowCount(len(self.current_template))
        for i, (op, params) in enumerate(self.current_template):
            self.template_table.setItem(i, 0, QTableWidgetItem(op))
            self.template_table.setItem(i, 1, QTableWidgetItem(str(params)))
    def _apply_template(self, template):
        stack = self.current_stack.copy()

        for op, params in template:
            if op == "plane":
                stack = np.array([plane_fit_subtract(f, **params) for f in stack])
            elif op == "line":
                stack = np.array([line_level(f, **params) for f in stack])
            elif op == "advanced_flatten":
                stack = np.array([self.advanced_flatten(frame) for frame in stack])
                self.status_label.setText("Advanced flatten applied.")
            elif op == "afmlevel_level":
                # Apply afmlevel leveling
                method = params.get("method", "plane")
                polyx = params.get("polyx", 1)
                polyy = params.get("polyy", 1)
                zero_median = params.get("zero_median", True)
                
                if AFMLEVEL_AVAILABLE:
                    try:
                        for i, frame in enumerate(stack):
                            frame = apply_level(frame, polyx=polyx, polyy=polyy, method=method)
                            if zero_median:
                                frame = subtract_median(frame)
                            stack[i] = frame
                        self.status_label.setText(f"afmlevel leveling ({method}) applied.")
                    except Exception as e:
                        print(f"afmlevel leveling failed: {e}")
                        self.status_label.setText("afmlevel failed, skipping.")
                else:
                    self.status_label.setText("afmlevel not available, skipping.")

            elif op == "median":
                stack = np.array([median_filter(f, **params) for f in stack])
            elif op == "despike":
                sigma = float(self.spin_despike_sigma.value())
                neigh = int(self.spin_despike_neighborhood.value())

                stack = np.array([
                    despike_outliers(f, k_sigma=sigma, neigh=neigh)[0]
                    for f in stack
                ])
            elif op == "smooth":
                method = self.combo_smooth.currentText()
                param = self.spin_smooth_sigma.value()
                
                stack = np.array([
                    smooth_filter(f, method, sigma=param, size=int(param) if method == "Kernel (mean) smooth" else param, polyorder=2)
                    for f in stack
                ])
            elif op == "histogram":
                low = params["low"]
                high = params["high"]
                stack = np.array([
                    np.clip(f, np.percentile(f, low), np.percentile(f, high))
                    for f in stack
                ])

            elif op == "polynomial":
                order = params.get("order", 2)
                stack = np.array([polynomial_flatten(f, order=order) for f in stack])
            elif op == "zmax":
                # Apply current grayscale Z max to all frames
                try:
                    zmax = float(self.z_grayscale_max_input.text())
                except ValueError:
                    self.status_label.setText("Invalid Z max value.")
                    continue

                stack = np.array([
                    np.clip(f, np.nanmin(f), zmax)
                    for f in stack
                ])
            elif op == "detect_objects":
                # Masks are computed per frame from the detection settings when needed
                self.status_label.setText("Object detection uses the current detection settings.")

            elif op == "fft_clean":
                stack = np.array([self.fft_clean(frame) for frame in stack])
                self.status_label.setText("FFT artifact removal applied.")
                
            

        self.processed_stack = stack.astype(np.float32)
        name = getattr(self, "current_template_name", None) or "unnamed"
        self._pending_history = [f"Template '{name}' applied"]
        self.update_preview()
        self._recompute_grayscale_max(self.processed_stack)
        self.status_label.setText("Template applied.")

    def _delete_template_operation(self):
        row = self.template_table.currentRow()
        if row < 0:
            self.status_label.setText("No operation selected.")
            return

        del self.current_template[row]
        self._refresh_template_table()
        self.status_label.setText("Operation removed.")

    def _apply_current_template(self):
        if not self.current_template:
            self.status_label.setText("No template defined.")
            return

        self._apply_template(self.current_template)
    def _on_template_clicked(self, item):
        name = item.text()
        template = self.meta.get("processing_templates", {}).get(name)
        if template:
            self._apply_template(template)
    def _templates_dir(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(root, "Templates")
        os.makedirs(path, exist_ok=True)
        return path

    def _save_current_template(self):
        if not self.current_template:
            self.status_label.setText("No template to save.")
            return

        path, _ = save_dialog(
            self,
            "afm_save_template",
            "Save template",
            os.path.join(self._templates_dir(), "template.json"),
            "JSON Files (*.json)"
        )
        if not path:
            return

        with open(path, "w") as fh:
            json.dump(self.current_template, fh, indent=2)

        self.status_label.setText(f"Template saved to {path}")

    def _load_template(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load processing template",
            self._templates_dir(),
            "Template files (*.json);;All files (*)"
        )
        if not path:
            return

        try:
            with open(path, "r") as fh:
                template = json.load(fh)
        except Exception as e:
            QMessageBox.warning(self, "MoviTrack", f"Could not load template:\n{e}")
            return

        if not isinstance(template, list):
            QMessageBox.warning(self, "MoviTrack", "Invalid template format.")
            return

        name = os.path.basename(path)
        self.meta.setdefault("processing_templates", {})[name] = template

        if not self.list_templates.findItems(name, Qt.MatchExactly):
            self.list_templates.addItem(name)

        self.current_template = template
        self.current_template_name = name
        self._refresh_template_table()

        self.status_label.setText(f"Template '{name}' loaded.")

        
    # -------------------------
    # Helpers
    # -------------------------
    
    def resizeEvent(self, event):
        """
        Force re-render of the current frame when the widget is resized,
        so that disp_w/disp_h are recalculated and the click<->image mapping remains accurate.
        """
        # Call the superclass's resizeEvent to maintain default behavior
        try:
            super().resizeEvent(event)
        except Exception:
            # In the rare case that the superclass does not have resizeEvent, ignore
            pass

        # Force re-render of the current frame (if update_frame exists)
        try:
            current = getattr(self, "current_frame", 0)
            # If update_frame accepts idx, call it with the current frame; otherwise, call without parameters
            try:
                self.update_frame(current)
            except TypeError:
                self.update_frame()
        except Exception:
            # We don't want a redraw error to break the resize
            pass
    def _load_settings(self):
        try:
            with open("movitrack_settings.json", "r") as fh:
                self.meta.update(json.load(fh))
        except Exception:
            pass  # archivo no existe o está corrupto
    def closeEvent(self, event):
        try:
            with open("movitrack_settings.json", "w") as fh:
                json.dump(self.meta, fh, indent=2)
        except Exception as e:
            print("Could not save settings:", e)

        super().closeEvent(event)

# Backwards compatibility name
AFMLoaderWindow = AFMLoaderWidget
