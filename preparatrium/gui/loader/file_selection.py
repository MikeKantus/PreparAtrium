"""Loader file list: filling the list and loading the selected files into a stack.

Part of AFMLoaderWidget: methods split from gui/afm_loader.py during the reorganization (code unchanged).
"""
import os
import json
import numpy as np
import cv2
import tifffile
from PySide6.QtWidgets import QListWidget, QListWidgetItem, QListWidgetItem
from PySide6.QtGui import QPixmap, QIcon
from PySide6.QtCore import Qt
from preparatrium.core.io.tiff import natural_path_key
from preparatrium.core.io.stack_loading import prepare_file_frames, combine_frames, derive_real_fps, normalize_z, z_range_metadata
from preparatrium.gui.widgets.qimage import numpy_to_qimage
from preparatrium.core.session import get_session_name, set_session_name, name_from_path
from playnano.processing.filters import vertical_flip


import logging

logger = logging.getLogger(__name__)


class FileSelectionMixin:
    """Loader file list: filling the list and loading the selected files into a stack."""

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

                    # The first image defines the reference size
                    if ref_shape is None:
                        ref_shape = shape

                    # Accept only if it matches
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
                        metadata = self._read_metadata_jpk(p)
                        if not (metadata or {}).get("_preparatrium_vertical_flip_applied"):
                            thumb = vertical_flip(thumb)
                        thumb_small = cv2.resize(thumb, (48, 48))
                        self.thumbnail_cache[p] = thumb_small
                    except Exception:
                        self.thumbnail_cache[p] = np.zeros((48, 48), dtype=np.uint8)

                thumb_small = self.thumbnail_cache[p]
                qimg = numpy_to_qimage(thumb_small)

                # Create the list item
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
                        logger.debug("DEBUG: error reading JSON .ASD: %s", e)  # Debug: error reading JSON .ASD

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
            key=natural_path_key,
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
                img = prepare_file_frames(img, file_meta)

                all_frames.append(img)
                file_metas.append(file_meta or {})
                total_frames += img.shape[0]
    
            except Exception as e:
                self.status_label.setText(f"Error loading {os.path.basename(p)}: {e}")
                return
        new_stack, message = combine_frames(all_frames, self.chk_allow_mixed_sizes.isChecked())
        if message is not None:
            self.status_label.setText(message)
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
        derive_real_fps(self.meta, self.resolve_meta_value)
    
        # ------------------------------------------------------------
        # Normalize Z: each frame starts from zero
        # ------------------------------------------------------------
        stack, zmax_list, is_asd_stack = normalize_z(new_stack, file_metas)

        self.original_stack = stack
        self.current_stack = stack.copy()

        # ------------------------------------------------------------
        # Global Zmax of the stack
        # ------------------------------------------------------------
        if zmax_list:
            z_meta, zmax_global = z_range_metadata(stack, zmax_list, is_asd_stack)
            self.meta.update(z_meta)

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
