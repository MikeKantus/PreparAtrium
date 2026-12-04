"""Loader file browser: folder preview, navigation, opening folders/files, file preview.

Part of AFMLoaderWidget: methods split from gui/afm_loader.py during the reorganization (code unchanged).
"""
import os
from PySide6.QtWidgets import QPushButton, QHBoxLayout, QVBoxLayout, QListWidget, QComboBox, QApplication, QSizePolicy, QCheckBox, QListWidgetItem, QToolButton, QLineEdit, QListView
from PySide6.QtGui import QIcon, QFont
from PySide6.QtCore import Qt, QSize
from preparatrium.core.io.jpk_qi import convert_qi_folder
from preparatrium.core.io.spm_stp import convert_stp_folder
from preparatrium.core.io.folder_cache import preprocess_folder_if_needed
from preparatrium.core.io.jpk_folder import preload_hsafm_folder
from preparatrium.core.session import set_session_name
from preparatrium.gui.widgets.file_dialogs import open_files_dialog, folder_dialog
from preparatrium.gui.utils import HelpIcon, get_help_text


class FileBrowserMixin:
    """Loader file browser: folder preview, navigation, opening folders/files, file preview."""

    def preview_folder_contents(self, item):
        path = item.data(Qt.UserRole)

        if not os.path.isdir(path):
            return

        # 1) JPK
        jpk_files = [f for f in os.listdir(path) if f.lower().endswith(".jpk")]
        if jpk_files:
            try:
                generated_tiffs = preload_hsafm_folder(path, path, self._read_metadata_jpk)
            except Exception as exc:
                self.status_label.setText(f"Preloader error: {exc}")
                return
            self._populate_from_file_list(generated_tiffs)
            self.status_label.setText(f"Preview folder: {os.path.basename(path)}")
            return

        # --- JPK-QI-IMAGE ---
        qi_files = [f for f in os.listdir(path) if f.lower().endswith(".jpk-qi-image")]
        if qi_files:
            generated_tiffs = convert_qi_folder(path, qi_files, self._read_file_to_frames)

            # 4) Show TIFFs in the bottom panel
            self._populate_from_file_list(generated_tiffs)
            self.status_label.setText(f"Preview folder: {os.path.basename(path)}")
            return

        # 3) STP
        stp_files = [f for f in os.listdir(path) if f.lower().endswith((".stp", ".spm", ".stm"))]
        if stp_files:
            generated_tiffs = convert_stp_folder(path, stp_files)

            self._populate_from_file_list(generated_tiffs)
            self.status_label.setText(f"Preview folder: {os.path.basename(path)}")
            return

        # 4) Normal TIFF/AVI (and ASD - shown as-is, not converted)
        self.list_files.clear()
        tif_files = []
        for name in os.listdir(path):
            full = os.path.join(path, name)
            if name.lower().endswith((".tif", ".avi", ".asd")):
                it = QListWidgetItem(name)
                it.setData(Qt.UserRole, full)
                self.list_files.addItem(it)
                # Only add TIF/AVI to thumbnails, not ASD
                if name.lower().endswith((".tif", ".avi")):
                    tif_files.append(full)

        if tif_files:
            self._populate_from_file_list(tif_files)

        self.status_label.setText(f"Preview folder: {os.path.basename(path)}")

    def _preprocess_folder_if_needed(self, folder):
        preprocess_folder_if_needed(folder, self._read_file_to_frames)

    def enter_folder(self, item):
        path = item.data(Qt.UserRole)

        if not os.path.isdir(path):
            return

        self.current_folder = path
        self.current_file_or_folder = path

        if any(name.lower().endswith(".jpk") for name in os.listdir(path)):
            try:
                generated_tiffs = preload_hsafm_folder(path, path, self._read_metadata_jpk)
            except Exception as exc:
                self.status_label.setText(f"Preloader error: {exc}")
                return
            self.list_file_preview.clear()
            for name in sorted(os.listdir(path)):
                full = os.path.join(path, name)
                if os.path.isdir(full) and not name.startswith(".preparatrium-jpk-"):
                    it = QListWidgetItem(name)
                    it.setData(Qt.UserRole, full)
                    self.list_file_preview.addItem(it)
            self._populate_from_file_list(generated_tiffs)
            return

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

        # ⭐ BOTTOM PANEL: TIFF, AVI, and ASD
        self.list_files.clear()
        tif_files = []

        for name in sorted(os.listdir(path)):
            full = os.path.join(path, name)
            if os.path.isfile(full):
                name_lower = name.lower()
                if name_lower.endswith((".tif", ".avi", ".asd")):
                    it = QListWidgetItem(name)
                    it.setData(Qt.UserRole, full)
                    # Mark ASD files for later identification
                    if name_lower.endswith(".asd"):
                        it.setData(Qt.UserRole + 1, "ASD")
                    self.list_files.addItem(it)
                    # Only add TIF/AVI to thumbnails, not ASD
                    if name_lower.endswith((".tif", ".avi")):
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
            self.current_folder = os.path.dirname(generated_tiffs[0])

            # ⭐ REFRESH EXPLORER TO SHOW TIFF ⭐
            self.populate_parent_combo(self.current_folder)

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

    def open_selected_folder_in_explorer(self):
        folder = folder_dialog(self, "afm_explore", "Select folder to explore")

        if folder:
            self.meta["last_open_folder_dir"] = folder
            self.current_file_or_folder = folder
            self.populate_parent_combo(folder)

    def populate_parent_combo(self, folder):
        """
        Show in the upper panel the folder that contains the files of the lower panel.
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
            # Show the AFM files inside that folder
            self._populate_from_folder(path)
            self.current_file_or_folder = path
            self.populate_parent_combo(path)

    def _build_file_browser(self):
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
        top_buttonsOpen.addWidget(HelpIcon(get_help_text("file_path")))
        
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
        
        # ASD controls - all in one row
        asd_control_layout = QHBoxLayout()
        
        self.combo_asd_mode = QComboBox()
        self.combo_asd_mode.addItem("First image only", "first")
        self.combo_asd_mode.addItem("Full stack", "full")
        asd_control_layout.addWidget(self.combo_asd_mode)
        asd_control_layout.addWidget(HelpIcon(get_help_text("asd_to_stack")))
        
        # Allow mixed sizes checkbox in the same row as ASD controls
        self.chk_allow_mixed_sizes = QCheckBox("Allow mixed images")
        self.chk_allow_mixed_sizes.setChecked(False)
        asd_control_layout.addWidget(self.chk_allow_mixed_sizes)
        
        # Extract ASD button in the same row
        self.btn_extract_asd = QPushButton("Extract asd")
        self.btn_extract_asd.setMaximumWidth(100)
        asd_control_layout.addWidget(self.btn_extract_asd)
        asd_control_layout.addWidget(HelpIcon(get_help_text("extract_asd")))
        asd_control_layout.addStretch()
        
        # Empty layout for backwards compatibility (can be removed later)
        asd_buttons_layout = QHBoxLayout()
        
        return top_bar, top_buttonsOpen, top_folders, asd_control_layout, asd_buttons_layout
