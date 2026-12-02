# gui/afm_loader.py
# (This file is the corrected version: histogram in a separate panel and without "Open Drift Panel")

import os
import copy
import json
import matplotlib.pyplot as plt
import h5py
import tifffile
from PySide6.QtWidgets import QWidget, QLabel, QVBoxLayout, QHBoxLayout, QGridLayout, QGridLayout
from scipy.ndimage import gaussian_filter, median_filter
from PySide6.QtGui import QFont
from AFMReader.asd import load_asd
from AFMReader.spm import load_spm
from PySide6.QtCore import Qt, QTimer, QEvent
from preparatrium.core.io.metadata import META_ALIASES
from preparatrium.gui.utils import HelpIcon, get_help_text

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

import logging

logger = logging.getLogger(__name__)

try:
    from playnano.io.loader import load_afm_stack
    HAS_PLAYNANO = True
except Exception as e:
    HAS_PLAYNANO = False
    logger.debug("DEBUG: PlayNano CANNOT be imported %s", e)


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

        top_bar, top_buttonsOpen, top_folders, asd_control_layout, asd_buttons_layout = self._build_file_browser()


        level_grid = self._build_filters()

        self._build_leveling()


        self._build_smoothing()
       
        self._build_flattening()

        self._build_advanced_actions()

        self._build_video_display()

        self._build_save()

        self._build_history()

        display_box, threshold_box, play_row, speed_row = self._build_display_playback()

        self._build_connections()
        explorer_col, files_col, filters_col, history_col, video_col = self._build_sections(level_grid, top_bar, top_buttonsOpen, top_folders, play_row, speed_row, asd_control_layout, asd_buttons_layout)

        template_col = self._build_template_panel()


        display_menu_col, meta_col = self._build_display_columns(display_box, threshold_box)


        self._build_grid(display_menu_col, explorer_col, files_col, filters_col, history_col, meta_col, template_col, video_col)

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
            pass  # file does not exist or is corrupt
    def closeEvent(self, event):
        try:
            with open("movitrack_settings.json", "w") as fh:
                json.dump(self.meta, fh, indent=2)
        except Exception as e:
            logger.warning("Could not save settings: %s", e)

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
        self.btn_extract_asd.clicked.connect(self.extract_selected_asd_files)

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

    def _build_sections(self, level_grid, top_bar, top_buttonsOpen, top_folders, play_row, speed_row, asd_control_layout, asd_buttons_layout):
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
        files_col.addLayout(asd_control_layout)
        files_col.addLayout(asd_buttons_layout)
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

        # C2: Video with playback controls and load/send panels
        video_col = QVBoxLayout()
        video_col.addLayout(preview_row)
        video_col.addLayout(play_row)
        video_col.addLayout(speed_row)
        video_col.addWidget(self.slider_time)
        video_col.addWidget(self.status_label)
        video_col.addWidget(self.progress)
        video_col.addWidget(self.group_load_from)
        video_col.addWidget(self.group_send_to)
        
        return explorer_col, files_col, filters_col, history_col, video_col

    def extract_selected_asd_files(self):
        """Extract (convert) all selected ASD files to TIFF and JSON."""
        from PySide6.QtWidgets import QFileDialog
        import os
        from preparatrium.core.io.asd import load_and_cache_asd
        
        # Get selected ASD files
        selected_items = self.list_files.selectedItems()
        asd_files = []
        
        for item in selected_items:
            path = item.data(Qt.UserRole)
            if path and path.lower().endswith(".asd"):
                asd_files.append(path)
        
        if not asd_files:
            self.status_label.setText("No ASD files selected.")
            return
        
        # Ask for output folder
        output_folder = QFileDialog.getExistingDirectory(
            self, 
            "Select output folder for ASD extraction"
        )
        
        if not output_folder:
            return
        
        # Convert each ASD file
        try:
            for asd_path in asd_files:
                asd_name = os.path.splitext(os.path.basename(asd_path))[0]
                output_base = os.path.join(output_folder, asd_name)
                
                # Load and cache (this creates JSON + TIFF files)
                load_and_cache_asd(asd_path)
                
                # Copy generated TIFF and JSON to output folder
                asd_dir = os.path.dirname(asd_path)
                json_src = os.path.join(asd_dir, asd_name + ".json")
                
                if os.path.exists(json_src):
                    import shutil
                    json_dst = os.path.join(output_folder, asd_name + ".json")
                    shutil.copy2(json_src, json_dst)
                
                # Copy all TIFF frames
                for entry in os.listdir(asd_dir):
                    if entry.startswith(asd_name + "_frame") and entry.lower().endswith(".tif"):
                        src = os.path.join(asd_dir, entry)
                        dst = os.path.join(output_folder, entry)
                        import shutil
                        shutil.copy2(src, dst)
            
            self.status_label.setText(f"Extracted {len(asd_files)} ASD files to {output_folder}")
        
        except Exception as e:
            self.status_label.setText(f"Error extracting ASD files: {e}")

    def _build_display_columns(self, display_box, threshold_box):
        meta_col = QVBoxLayout()
        meta_col.addWidget(self.meta_frame)

        # C1: Display menu (thresholds, overlay, text, grayscale, etc.)
        display_menu_col = QVBoxLayout()
        display_menu_col.addWidget(display_box)
        display_menu_col.addWidget(threshold_box)
        
        return display_menu_col, meta_col

    def _build_grid(self, display_menu_col, explorer_col, files_col, filters_col, history_col, meta_col, template_col, video_col):
        # ============================================================
        #  FINAL GRID LAYOUT
        # ============================================================

        main_layout = QGridLayout()
        self.setLayout(main_layout)

        # Row 1
        main_layout.addLayout(explorer_col, 0, 0)        # A1
        main_layout.addLayout(files_col, 0, 1)           # B1
        main_layout.addLayout(display_menu_col, 0, 2)    # C1 (Display menu: thresholds, overlay, etc.)
        main_layout.addLayout(meta_col, 0, 3)            # D1

        # Row 2
        main_layout.addLayout(template_col, 1, 0)      # A2
        main_layout.addLayout(filters_col, 1, 1)       # B2
        main_layout.addLayout(video_col, 1, 2)         # C2 (Video with playback controls)
        main_layout.addLayout(history_col, 1, 3)       # D2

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
