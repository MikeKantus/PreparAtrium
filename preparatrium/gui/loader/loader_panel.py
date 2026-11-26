# gui/afm_loader.py
# (This file is the corrected version: histogram in a separate panel and without "Open Drift Panel")

import os
import io
import copy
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
from preparatrium.gui.movitrack.movitrack_window import MoviTrackWindow
from AFMReader.spm import load_spm
from PySide6.QtCore import Qt, QTimer, QSize, QEvent
from preparatrium.gui.widgets.wrapped_label import WrappedLabel
from preparatrium.gui.widgets.qimage import frame_to_qimage_safe
from preparatrium.paths import TEMPLATES_DIR
from preparatrium.core.io.metadata import META_ALIASES, resolve_meta_value
from preparatrium.core.io.jpk import read_metadata_jpk
from preparatrium.core.io.tiff import load_tiff_with_metadata, natural_path_key
from preparatrium.core.io.asd import find_asd_cache
from preparatrium.core.io.jpk_qi import convert_qi_folder
from preparatrium.core.io.asd import convert_asd_folder
from preparatrium.core.io.spm_stp import convert_stp_folder
from preparatrium.core.io.stack_loading import (
    read_file_to_frames, prepare_file_frames, combine_frames, derive_real_fps, normalize_z,
    z_range_metadata,
)
from preparatrium.core.io.folder_cache import preprocess_folder_if_needed
from preparatrium.core.io.video import (
    find_video_sidecar, read_video_sidecar, read_video_frames, parse_video_calibration, build_video_meta,
)
from preparatrium.gui.widgets.qimage import numpy_to_qimage
from preparatrium.core.processing.basic_filters import apply_basic_filters
from preparatrium.core.processing.advanced_pipeline import LINE_OPTIONS, apply_advanced_pipeline
from preparatrium.core.processing.histogram import histogram_clip_stack
from preparatrium.core.processing.remove_lines import remove_lines_in_frames
from preparatrium.core.processing.templates import TEMPLATE_OPERATIONS, apply_template, read_template, write_template
from preparatrium.core.processing.grayscale import grayscale_metadata
from preparatrium.core.export.video import write_avi, write_metadata_json
from preparatrium.core.export.frames import frame_metadata, write_frame_image, write_frame_metadata
from preparatrium.gui.styles.app_theme import section_title
from preparatrium.core.io.jpk_folder import preload_hsafm_folder
from preparatrium.core.processing.smoothing import smooth_filter, smooth_filter
from preparatrium.core.processing.despike import despike_outliers
from preparatrium.core.processing.line_level import line_level
from preparatrium.core.processing.median import median_filter
from preparatrium.core.processing.plane_level import plane_fit_subtract
from preparatrium.core.annotations import annotate_frame, get_display_range, COLOR_PALETTES
from preparatrium.core.processing.remove_lines import remove_lines
from preparatrium.core.processing.advanced_flatten import masked_flatten, ROW_METHODS
from preparatrium.core.processing.fft_clean import masked_fft_clean
from preparatrium.core.processing.segmentation import (
    METHODS as SEG_METHODS, BACKGROUNDS as SEG_BACKGROUNDS,
    DEFAULT_PARAMS as SEG_DEFAULTS, segment_frame,
)
from preparatrium.core.session import (
    get_session_name,
    set_session_name,
    default_filename,
    name_from_path,
)
from preparatrium.gui.widgets.file_dialogs import (
    save_dialog,
    open_dialog,
    open_files_dialog,
    folder_dialog,
)

from playnano.processing.filters import (
    remove_plane,
    row_median_align,
    zero_mean,
    polynomial_flatten,
    gaussian_filter,
    vertical_flip,
)
from preparatrium.gui.loader.file_browser import FileBrowserMixin
from preparatrium.gui.loader.file_selection import FileSelectionMixin
from preparatrium.gui.loader.metadata_panel import MetadataPanelMixin
from preparatrium.gui.loader.video_panel import VideoPanelMixin
from preparatrium.gui.loader.filters_panel import FiltersPanelMixin
from preparatrium.gui.loader.advanced_tools import AdvancedToolsMixin
from preparatrium.gui.loader.preview import PreviewMixin
from preparatrium.gui.loader.playback import PlaybackMixin
from preparatrium.gui.loader.save_panel import SavePanelMixin
from preparatrium.gui.loader.templates_panel import TemplatesPanelMixin

try:
    from playnano.io.loader import load_afm_stack
    HAS_PLAYNANO = True
except Exception as e:
    HAS_PLAYNANO = False
    print("DEBUG: PlayNano CANNOT be imported", e)














    

class AFMLoaderWidget(
    FileBrowserMixin,
    FileSelectionMixin,
    MetadataPanelMixin,
    VideoPanelMixin,
    FiltersPanelMixin,
    AdvancedToolsMixin,
    PreviewMixin,
    PlaybackMixin,
    SavePanelMixin,
    TemplatesPanelMixin,
    QWidget,
):
    # Any new preview (filters, accept, reload...) drops the live object mask
    @property
    def processed_stack(self):
        return self._processed_stack

    @processed_stack.setter
    def processed_stack(self, value):
        self._processed_stack = value
        self._pending_history = []
        self._deactivate_mask()

    def __init__(self, main_window=None):
        super().__init__()
        self.main_window = main_window
        self._mask_active = False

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
        self.meta_aliases = copy.deepcopy(META_ALIASES)

        # --- Fonts ---
        self.btn_font = QFont()
        self.btn_font.setPointSize(10)

        top_bar, top_buttonsOpen, top_folders = self._build_file_browser()


        level_grid = self._build_filters()

        self._build_leveling()


        self._build_smoothing()
       
        self._build_flattening()

        self._build_advanced_actions()

        self._build_video_display()

        self._build_save()

        self._build_history()

        display_box, play_row, speed_row = self._build_display_playback()

        self._build_connections()
        explorer_col, files_col, filters_col, history_col, video_col = self._build_sections(level_grid, top_bar, top_buttonsOpen, top_folders)

        template_col = self._build_template_panel()
       


        display_col, meta_col = self._build_display_columns(display_box, play_row, speed_row)


        self._build_grid(display_col, explorer_col, files_col, filters_col, history_col, meta_col, template_col, video_col)

        # ============================================================
        #  TIMER + INITIAL LOAD
        # ============================================================

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._advance_frame)

        self.populate_parent_combo(self.current_file_or_folder)








      






    





            













    def closeEvent(self, event):
        try:
            if hasattr(self, "_thread") and self._thread is not None:
                self._thread.quit()
                self._thread.wait()
        except Exception:
            pass
        event.accept()



    















    

    
    # -------------------------
    # Overlay and preview helpers
    # -------------------------
    # Saved videos/frames are rendered inside this box so overlays stay sharp
    SAVE_TARGET = (1024, 1024)






    def eventFilter(self, obj, event):
        if obj is self.label_preview and event.type() == QEvent.MouseButtonPress:
            if event.button() == Qt.RightButton:
                self._pick_line_at(event.position(), apply_on_second=True)
                return True
            if self.btn_pick_lines.isChecked() and event.button() == Qt.LeftButton:
                self._pick_line_at(event.position())
                return True
        return super().eventFilter(obj, event)





    










     
        









        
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

    def _build_connections(self):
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

        self.btn_apply.clicked.connect(self.apply_filters)
        self.btn_apply_advanced.clicked.connect(lambda: self.apply_advanced_pipeline(self.current_stack))
        self.btn_accept.clicked.connect(self.accept_preview)
        self.btn_restart.clicked.connect(self.restart_editing)

        self.btn_delete_history.clicked.connect(self._clear_history)
     

        self.slider_lower.valueChanged.connect(self.on_histogram_slider_changed)
        self.slider_upper.valueChanged.connect(self.on_histogram_slider_changed)
        self.z_grayscale_max_input.editingFinished.connect(self._update_grayscale_z_max)
        self.btn_set_grayscale_median.clicked.connect(self._set_grayscale_to_median)
        self.btn_set_grayscale_max.clicked.connect(self._set_grayscale_to_max)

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

    def _build_sections(self, level_grid, top_bar, top_buttonsOpen, top_folders):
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
        filters_col.addLayout(level_grid)
        filters_col.addWidget(self.group_advanced_level)
        filters_col.addWidget(self.group_advanced_smooth)
        filters_col.addWidget(self.group_advanced_flat)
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
        return explorer_col, files_col, filters_col, history_col, video_col

    def _build_display_columns(self, display_box, play_row, speed_row):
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
        return display_col, meta_col

    def _build_grid(self, display_col, explorer_col, files_col, filters_col, history_col, meta_col, template_col, video_col):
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

# Backwards compatibility name
AFMLoaderWindow = AFMLoaderWidget
