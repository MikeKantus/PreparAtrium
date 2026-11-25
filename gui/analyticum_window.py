# gui/analyticum_window.py
"""Analyticum: load several exported CSVs (vector field, particle vectors, MSD tracks)
and compare their motion statistics, always keeping track of each file's source.
Core loading/stats live in core/analyticum.py.
"""
import csv
import os

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QGridLayout, QHBoxLayout, QInputDialog,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QPushButton, QSpinBox, QSplitter,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from core.analyticum import (
    KIND_MSD, KIND_MSD_TRACKS, KIND_TRAJECTORIES, KIND_VECTORS, load_many, stats_table, summarize,
)
from core.session_name import save_dialog, open_files_dialog
from gui.styles.app_theme import section_title

# Type detection from filename patterns
def detect_type_from_filename(filename):
    """Detect CSV type from filename patterns before loading."""
    filename_lower = filename.lower()
    
    # Particle vectors: particleV{N}.csv
    if "particlev" in filename_lower:
        return KIND_VECTORS, "particle_vectors"
    
    # Vector field: _VF_*.csv
    if "_vf_" in filename_lower or "_vector_field" in filename_lower:
        return KIND_VECTORS, "vector_field"
    
    # MSD: _msd.csv or msd_tracks
    if "_msd.csv" in filename_lower:
        return KIND_MSD, "msd"
    
    if "msd_tracks" in filename_lower or "_msd_tracks.csv" in filename_lower:
        return KIND_MSD_TRACKS, "msd_tracks"
    
    # Trajectories: segment_tracks, motion_decomposition
    if "segment_tracks" in filename_lower or "trajectories" in filename_lower:
        return KIND_TRAJECTORIES, "trajectories"
    
    if "motion_decomposition" in filename_lower:
        return KIND_TRAJECTORIES, "motion_decomposition"
    
    # Profiles
    if "profiles" in filename_lower:
        return None, "profiles"  # Custom type
    
    return None, None

QUANTITIES = {
    "Magnitude (px)": "magnitude_px",
    "Magnitude (nm)": "magnitude_nm",
    "Angle (deg)": "angle",
    "Displacement dx (px)": "dx_px",
    "Displacement dy (px)": "dy_px",
    "Position x (px)": "x_px",
    "Position y (px)": "y_px",
}

STAT_COLUMNS = [
    ("name", "File"), ("kind", "Type"), ("series", "Series"), ("n", "N"),
    ("mag_px_mean", "|v| mean px"), ("mag_px_median", "|v| med px"), ("mag_px_std", "|v| std px"),
    ("mag_nm_mean", "|v| mean nm"), ("angle_mean_deg", "Angle mean °"), ("angle_R", "R"),
    ("dx_mean_px", "dx mean px"), ("dy_mean_px", "dy mean px"), ("net_mag_px", "Net |v| px"),
    ("n_tracks", "Tracks"), ("D_mean", "D mean"), ("D_median", "D med"), ("alpha_mean", "α mean"),
    ("alpha", "α"), ("msd_last", "MSD last"), ("tau_last", "τ last"), ("n_lags", "Lags"),
]


def _quantity_values(lc, quantity):
    if quantity == "angle":
        h = [c.lower() for c in lc.header]
        if "angle_deg_clockwise_from_right" in h:
            return lc.column("angle_deg_clockwise_from_right")
        return np.degrees(np.arctan2(lc.column("dy_px"), lc.column("dx_px"))) % 360.0
    return lc.column(QUANTITIES[quantity])


class AnalyticumWindow(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("PreparAtrium - Analyticum")
        self.resize(1400, 800)
        
        # Two separate lists: loaded files and analysis files
        self.all_files = []  # All loaded files (load center)
        self.analysis_files = []  # Files selected for analysis (analysis center)
        
        # Track loaded files by suffix for overlay grouping
        self.files_by_suffix = {}  # {suffix: [files]}
        
        # List widgets
        self.list_loaded = QListWidget()  # Load center
        self.list_analysis = QListWidget()  # Analysis center

        self.list_loaded.itemDoubleClicked.connect(self._rename_file)
        self.list_analysis.itemChanged.connect(self._refresh)
        
        self.btn_add = QPushButton("Add CSV(s)...")
        self.btn_rename = QPushButton("Rename selected")
        self.btn_move_to_analysis = QPushButton("Move to Analysis >>")
        self.btn_remove_loaded = QPushButton("Remove selected")
        self.btn_clear_all = QPushButton("Clear all")
        
        self.btn_add.clicked.connect(self.add_csvs)
        self.btn_rename.clicked.connect(self._rename_selected)
        self.btn_move_to_analysis.clicked.connect(self._move_to_analysis)
        self.btn_remove_loaded.clicked.connect(self._remove_loaded_selected)
        self.btn_clear_all.clicked.connect(self.clear_all)
        
        # Analysis list buttons
        self.btn_remove_analysis = QPushButton("<< Remove from Analysis")
        self.btn_clear_analysis = QPushButton("Clear Analysis")
        self.btn_remove_analysis.clicked.connect(self._remove_from_analysis)
        self.btn_clear_analysis.clicked.connect(self.clear_analysis)
        
        # Export button (for analysis files)
        self.btn_export = QPushButton("Export stats CSV...")
        self.btn_export.clicked.connect(self.export_stats)

        self.combo_quantity = QComboBox()
        self.combo_quantity.addItems(list(QUANTITIES))
        self.combo_quantity.currentTextChanged.connect(self._refresh)
        
        # Analysis mode selector
        self.combo_analysis_mode = QComboBox()
        self.combo_analysis_mode.addItems([
            "Overview",
            "By Particle/Track",
            "Statistical Comparison",
            "Time Series",
            "Distribution Analysis"
        ])
        self.combo_analysis_mode.currentTextChanged.connect(self._refresh)
        self.status = QLabel("Load CSVs exported from MoviTrack (vector field / particle vectors / MSD)")

        # Figure with adjustable size
        self.fig_width = 10
        self.fig_height = 6
        self.fig_dpi = 110
        self.fig = Figure(figsize=(self.fig_width, self.fig_height), dpi=self.fig_dpi)
        self.canvas = FigureCanvas(self.fig)
        self.ax_main = self.fig.add_subplot(121)
        self.ax_side = self.fig.add_subplot(122)

        self.table = QTableWidget(0, len(STAT_COLUMNS))
        self.table.setHorizontalHeaderLabels([label for _, label in STAT_COLUMNS])

        # Load center (left top)
        load_group = QWidget()
        load_layout = QVBoxLayout(load_group)
        load_layout.addWidget(section_title("Load Center (all loaded CSVs)"))
        load_layout.addWidget(self.list_loaded, 1)
        
        load_buttons = QHBoxLayout()
        load_buttons.addWidget(self.btn_add)
        load_buttons.addWidget(self.btn_rename)
        load_buttons.addWidget(self.btn_move_to_analysis)
        load_buttons.addWidget(self.btn_remove_loaded)
        load_buttons.addWidget(self.btn_clear_all)
        load_layout.addLayout(load_buttons)
        
        # Analysis center (left bottom)
        analysis_group = QWidget()
        analysis_layout = QVBoxLayout(analysis_group)
        analysis_layout.addWidget(section_title("Analysis Center (files to analyze)"))
        analysis_layout.addWidget(self.list_analysis, 1)
        
        analysis_buttons = QHBoxLayout()
        analysis_buttons.addWidget(self.btn_remove_analysis)
        analysis_buttons.addWidget(self.btn_clear_analysis)
        analysis_layout.addLayout(analysis_buttons)
        
        # Left panel with both centers
        left = QVBoxLayout()
        left.addWidget(load_group, 1)
        left.addWidget(analysis_group, 1)
        left.addWidget(self.status)

        right = QVBoxLayout()
        qrow = QHBoxLayout()
        qrow.addWidget(QLabel("Quantity:"))
        qrow.addWidget(self.combo_quantity, 1)
        right.addLayout(qrow)
        
        # Analysis mode selection
        analysis_row = QHBoxLayout()
        analysis_row.addWidget(QLabel("Analysis Mode:"))
        analysis_row.addWidget(self.combo_analysis_mode, 1)
        right.addLayout(analysis_row)
        
        # Filter controls
        self.filter_group = QWidget()
        filter_layout = QHBoxLayout(self.filter_group)
        filter_layout.addWidget(QLabel("Filter:"))
        
        self.combo_filter_type = QComboBox()
        self.combo_filter_type.addItems(["None", "Magnitude (px)", "Magnitude (nm)", "Angle", "D", "Alpha", "Frame"])
        self.combo_filter_type.currentTextChanged.connect(self._update_filter_ui)
        filter_layout.addWidget(self.combo_filter_type)
        
        self.filter_min = QDoubleSpinBox()
        self.filter_min.setRange(-1e10, 1e10)
        self.filter_min.setValue(0)
        self.filter_min.setSuffix(" min")
        self.filter_min.valueChanged.connect(self._refresh)
        filter_layout.addWidget(self.filter_min)
        
        self.filter_max = QDoubleSpinBox()
        self.filter_max.setRange(-1e10, 1e10)
        self.filter_max.setValue(1e10)
        self.filter_max.setSuffix(" max")
        self.filter_max.valueChanged.connect(self._refresh)
        filter_layout.addWidget(self.filter_max)
        
        self.check_outliers = QCheckBox("Highlight outliers")
        self.check_outliers.stateChanged.connect(self._refresh)
        filter_layout.addWidget(self.check_outliers)
        
        right.addWidget(self.filter_group)
        
        # Advanced analysis buttons
        analysis_buttons = QHBoxLayout()
        self.btn_correlation = QPushButton("Correlation Matrix...")
        self.btn_correlation.clicked.connect(self.compute_correlation)
        analysis_buttons.addWidget(self.btn_correlation)
        
        self.btn_export_particle = QPushButton("Export by Particle/Track...")
        self.btn_export_particle.clicked.connect(self.export_by_particle)
        analysis_buttons.addWidget(self.btn_export_particle)
        
        self.btn_report = QPushButton("Generate Report...")
        self.btn_report.clicked.connect(self.generate_report)
        analysis_buttons.addWidget(self.btn_report)
        
        self.btn_auto_fit = QPushButton("Auto Fit")
        self.btn_auto_fit.clicked.connect(self.auto_fit_plot)
        self.btn_auto_fit.setToolTip("Auto-adjust plot size based on content")
        analysis_buttons.addWidget(self.btn_auto_fit)
        
        self.btn_plot_size = QPushButton("Plot Size...")
        self.btn_plot_size.clicked.connect(self.adjust_plot_size)
        analysis_buttons.addWidget(self.btn_plot_size)
        
        right.addLayout(analysis_buttons)
        right.addWidget(self.canvas, 1)
        right.addWidget(section_title("Statistics (source kept in File/path)"))
        right.addWidget(self.table, 1)
        right.addWidget(self.btn_export)

        splitter = QSplitter(Qt.Horizontal)
        lw = QWidget()
        lw.setLayout(left)
        rw = QWidget()
        rw.setLayout(right)
        splitter.addWidget(lw)
        splitter.addWidget(rw)
        splitter.setSizes([380, 1000])
        main = QVBoxLayout(self)
        main.addWidget(splitter)

    # ------------------------------------------------------------
    def add_csvs(self):
        paths, _ = open_files_dialog(
            self, "analyticum_open", "Load exported CSVs", "", "CSV Files (*.csv)")
        if not paths:
            return
        loaded, errors = load_many(paths)
        for lc in loaded:
            # Group by suffix
            suffix = self._get_suffix(lc.name)
            if suffix not in self.files_by_suffix:
                self.files_by_suffix[suffix] = []
            self.files_by_suffix[suffix].append(lc)
            
            # Get additional info based on type
            info = self._get_type_info(lc)
            display_name = self._get_display_name(lc)
            item = QListWidgetItem(f"{display_name}  [{lc.kind}] {info}")
            item.setData(Qt.UserRole, lc)
            item.setToolTip(lc.path)
            item.setFlags(item.flags() | Qt.ItemIsEditable)
            self.list_loaded.addItem(item)
            self.all_files.append(lc)
        msg = f"Loaded {len(loaded)} CSV(s)"
        for p, e in errors:
            msg += f"; skipped {os.path.basename(p)} ({e})"
        self.status.setText(msg)
        self._update_load_center()

    def _get_suffix(self, filename):
        """Extract suffix from filename for grouping."""
        name_lower = filename.lower()
        if "_vf_consecutive" in name_lower:
            return "VF_Consecutive"
        elif "_vf_firstlast" in name_lower:
            return "VF_FirstLast"
        elif "_vf_consecutive_masked" in name_lower:
            return "VF_Consecutive_masked"
        elif "_vf_firstlast_masked" in name_lower:
            return "VF_FirstLast_masked"
        elif "_heatmap" in name_lower:
            return "Heatmap"
        elif "_heatmap_masked" in name_lower:
            return "Heatmap_masked"
        elif "particlev" in name_lower:
            return "ParticleV"
        elif "_msd" in name_lower:
            return "MSD"
        elif "msd_tracks" in name_lower:
            return "MSD_Tracks"
        elif "trajectories" in name_lower or "segment_tracks" in name_lower:
            return "Trajectories"
        return "Other"

    def _get_display_name(self, lc):
        """Get a shorter display name from the filename."""
        # Remove common prefixes and long timestamps
        name = os.path.basename(lc.path)
        name_no_ext = os.path.splitext(name)[0]
        
        # Try to extract meaningful parts
        parts = name_no_ext.split('_')
        if len(parts) > 0:
            # Keep last few meaningful parts
            meaningful = []
            for part in parts:
                if part and not part.startswith('2026') and not part.startswith('2025'):
                    # Skip timestamps and keep rest
                    meaningful.append(part)
            if meaningful:
                return '_'.join(meaningful[-4:])  # Keep last 4 parts
        return name_no_ext

    def _update_load_center(self):
        """Update the load center list with current files."""
        self.list_loaded.clear()
        for lc in self.all_files:
            info = self._get_type_info(lc)
            display_name = self._get_display_name(lc)
            item = QListWidgetItem(f"{display_name}  [{lc.kind}] {info}")
            item.setData(Qt.UserRole, lc)
            item.setToolTip(lc.path)
            item.setFlags(item.flags() | Qt.ItemIsEditable)
            self.list_loaded.addItem(item)

    def _get_type_info(self, lc):
        """Get additional descriptive info based on CSV type."""
        if lc.kind == KIND_VECTORS:
            if "particlev" in lc.name.lower():
                # Extract particle count from filename like particleV5.csv
                import re
                match = re.search(r'particlev(\d+)', lc.name.lower())
                if match:
                    return f"(particle vectors, {match.group(1)} pts)"
                return "(particle vectors)"
            return "(vector field)"
        elif lc.kind == KIND_MSD:
            return "(MSD series)"
        elif lc.kind == KIND_MSD_TRACKS:
            return "(MSD per track)"
        elif lc.kind == KIND_TRAJECTORIES:
            return "(trajectories)"
        return ""

    def _rename_file(self, item):
        """Rename a file in the load center."""
        old_text = item.text()
        # Extract just the name part (before [kind])
        name_part = old_text.split('[')[0].strip()
        new_name, ok = QInputDialog.getText(
            self, "Rename CSV", "New name:", text=name_part)
        if ok and new_name:
            lc = item.data(Qt.UserRole)
            lc.name = new_name  # Update the name
            self._update_load_center()
            self._refresh()

    def _rename_selected(self):
        """Rename selected files in load center."""
        items = self.list_loaded.selectedItems()
        if items:
            self._rename_file(items[0])

    def _move_to_analysis(self):
        """Move selected files from load center to analysis center."""
        items = self.list_loaded.selectedItems()
        if not items:
            self.status.setText("No files selected to move")
            return
        
        moved_count = 0
        for item in items:
            lc = item.data(Qt.UserRole)
            if lc not in self.analysis_files:
                self.analysis_files.append(lc)
                
                # Add to analysis list
                info = self._get_type_info(lc)
                display_name = self._get_display_name(lc)
                analysis_item = QListWidgetItem(f"{display_name}  [{lc.kind}] {info}")
                analysis_item.setData(Qt.UserRole, lc)
                analysis_item.setToolTip(lc.path)
                analysis_item.setCheckState(Qt.Checked)
                self.list_analysis.addItem(analysis_item)
                moved_count += 1
        
        if moved_count > 0:
            self.status.setText(f"Moved {moved_count} file(s) to analysis center")
            self._refresh()

    def _remove_loaded_selected(self):
        """Remove selected files from load center."""
        items = self.list_loaded.selectedItems()
        if not items:
            return
        
        removed_count = 0
        for item in items:
            lc = item.data(Qt.UserRole)
            if lc in self.all_files:
                self.all_files.remove(lc)
                # Also remove from analysis if present
                if lc in self.analysis_files:
                    self.analysis_files.remove(lc)
                    # Remove from analysis list
                    for i in range(self.list_analysis.count()):
                        analysis_item = self.list_analysis.item(i)
                        if analysis_item.data(Qt.UserRole) == lc:
                            self.list_analysis.takeItem(i)
                            break
                removed_count += 1
            self.list_loaded.takeItem(self.list_loaded.row(item))
        
        if removed_count > 0:
            self._update_load_center()
            self.status.setText(f"Removed {removed_count} file(s)")
            self._refresh()

    def _remove_from_analysis(self):
        """Remove selected files from analysis center."""
        items = self.list_analysis.selectedItems()
        if not items:
            return
        
        removed_count = 0
        for item in items:
            lc = item.data(Qt.UserRole)
            if lc in self.analysis_files:
                self.analysis_files.remove(lc)
                removed_count += 1
            self.list_analysis.takeItem(self.list_analysis.row(item))
        
        if removed_count > 0:
            self.status.setText(f"Removed {removed_count} file(s) from analysis")
            self._refresh()

    def clear_all(self):
        """Clear all files from both centers."""
        self.all_files = []
        self.analysis_files = []
        self.files_by_suffix = {}
        self.list_loaded.clear()
        self.list_analysis.clear()
        self._refresh()
        self.status.setText("All files cleared")

    def clear_analysis(self):
        """Clear analysis center only."""
        self.analysis_files = []
        self.list_analysis.clear()
        self._refresh()
        self.status.setText("Analysis center cleared")

    def _update_filter_ui(self, text):
        """Update filter UI based on selected filter type."""
        if text == "None":
            self.filter_min.setEnabled(False)
            self.filter_max.setEnabled(False)
        else:
            self.filter_min.setEnabled(True)
            self.filter_max.setEnabled(True)
            # Set reasonable defaults based on filter type
            if "magnitude" in text.lower():
                self.filter_min.setValue(0)
                self.filter_max.setValue(1000)
            elif text == "Angle":
                self.filter_min.setValue(0)
                self.filter_max.setValue(360)
            elif text in ["D", "Alpha"]:
                self.filter_min.setValue(-1)
                self.filter_max.setValue(10)
            elif text == "Frame":
                self.filter_min.setValue(0)
                self.filter_max.setValue(10000)

    def _apply_filters(self, lc, quantity):
        """Apply filters to loaded CSV data."""
        filter_type = self.combo_filter_type.currentText()
        if filter_type == "None":
            return None  # No filtering
        
        try:
            if filter_type == "Magnitude (px)":
                vals = _quantity_values(lc, "Magnitude (px)")
                mask = (vals >= self.filter_min.value()) & (vals <= self.filter_max.value())
                return mask
            elif filter_type == "Magnitude (nm)":
                vals = _quantity_values(lc, "Magnitude (nm)")
                mask = (vals >= self.filter_min.value()) & (vals <= self.filter_max.value())
                return mask
            elif filter_type == "Angle":
                vals = _quantity_values(lc, "Angle (deg)")
                mask = (vals >= self.filter_min.value()) & (vals <= self.filter_max.value())
                return mask
            elif filter_type == "D" and lc.kind == KIND_MSD_TRACKS:
                d_col = lc.find_column("d_")
                if d_col:
                    vals = lc.column(d_col)
                    mask = (vals >= self.filter_min.value()) & (vals <= self.filter_max.value())
                    return mask
            elif filter_type == "Alpha" and lc.kind == KIND_MSD_TRACKS:
                alpha_col = lc.find_column("alpha")
                if alpha_col:
                    vals = lc.column(alpha_col)
                    mask = (vals >= self.filter_min.value()) & (vals <= self.filter_max.value())
                    return mask
            elif filter_type == "Frame" and lc.kind == KIND_TRAJECTORIES:
                frame_col = "frame"
                if frame_col in [h.lower() for h in lc.header]:
                    vals = lc.column(frame_col)
                    mask = (vals >= self.filter_min.value()) & (vals <= self.filter_max.value())
                    return mask
        except:
            pass
        return None

    def _detect_outliers(self, vals):
        """Detect outliers using IQR method."""
        if len(vals) < 10:
            return np.zeros(len(vals), dtype=bool)
        q1 = np.percentile(vals[np.isfinite(vals)], 25)
        q3 = np.percentile(vals[np.isfinite(vals)], 75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        return (vals < lower) | (vals > upper)

    def selected_files(self):
        """Get files from analysis center that are checked."""
        out = []
        for i in range(self.list_analysis.count()):
            item = self.list_analysis.item(i)
            if item.checkState() == Qt.Checked:
                out.append(item.data(Qt.UserRole))
        return out

    # ------------------------------------------------------------
    def _refresh(self, *_):
        files = self.selected_files()
        self.combo_quantity.setEnabled(any(f.kind == KIND_VECTORS for f in files))
        
        # Update analysis based on mode
        analysis_mode = self.combo_analysis_mode.currentText()
        self._fill_table(files)
        
        # Get filter info
        filter_info = {
            'type': self.combo_filter_type.currentText(),
            'min': self.filter_min.value(),
            'max': self.filter_max.value(),
            'outliers': self.check_outliers.isChecked()
        }
        
        self._plot(files, analysis_mode, filter_info)
        
        kinds = {}
        for f in files:
            kinds[f.kind] = kinds.get(f.kind, 0) + 1
        self.status.setText(
            f"{len(files)} file(s) selected " +
            (", ".join(f"{k}×{v}" for k, v in kinds.items()) if kinds else "(none)"))

    def _fill_table(self, files):
        rows = stats_table(files) if files else []
        self.table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, (key, _label) in enumerate(STAT_COLUMNS):
                val = row.get(key, "")
                if isinstance(val, float):
                    val = f"{val:.4g}"
                    # Highlight outliers if enabled
                    if self.check_outliers.isChecked() and key in ["mag_px_mean", "mag_nm_mean", "D_mean", "alpha_mean"]:
                        try:
                            if isinstance(val, str):
                                v = float(val)
                            else:
                                v = val
                            # Simple outlier detection - values that are very high
                            if v > 1000 or v < -100:
                                val = f"{val} *OUTLIER*"
                        except:
                            pass
                self.table.setItem(r, c, QTableWidgetItem(str(val)))
        self.table.resizeColumnsToContents()

    def _plot(self, files, analysis_mode="Overview", filter_info=None):
        if filter_info is None:
            filter_info = {'type': 'None', 'min': 0, 'max': 1e10, 'outliers': False}
        
        quantity = self.combo_quantity.currentText()
        vec = [f for f in files if f.kind == KIND_VECTORS]
        msd = [f for f in files if f.kind == KIND_MSD]
        trk = [f for f in files if f.kind == KIND_MSD_TRACKS]
        trajectories = [f for f in files if f.kind == KIND_TRAJECTORIES]
        polar_side = bool(vec) and QUANTITIES[quantity] == "angle"
        self.fig.clear()
        
        # Handle different analysis modes
        if analysis_mode == "By Particle/Track":
            self._plot_by_particle_track(files, quantity, filter_info)
            return
        elif analysis_mode == "Statistical Comparison":
            self._plot_statistical_comparison(files, quantity, filter_info)
            return
        elif analysis_mode == "Time Series":
            self._plot_time_series(files, quantity, filter_info)
            return
        elif analysis_mode == "Distribution Analysis":
            self._plot_distribution_analysis(files, quantity, filter_info)
            return
        else:  # Overview
            self._plot_overview(files, quantity, polar_side, filter_info)
            return
        
        # This should not be reached, but just in case
        self.fig.tight_layout()
        self.canvas.draw()

    def _plot_overview(self, files, quantity, polar_side, filter_info):
        """Standard overview plot showing all data types."""
        vec = [f for f in files if f.kind == KIND_VECTORS]
        filter_type = filter_info.get('type', 'None')
        filter_min = filter_info.get('min', 0)
        filter_max = filter_info.get('max', 1e10)
        show_outliers = filter_info.get('outliers', False)
        msd = [f for f in files if f.kind == KIND_MSD]
        trk = [f for f in files if f.kind == KIND_MSD_TRACKS]
        
        self.ax_main = self.fig.add_subplot(121)
        self.ax_side = self.fig.add_subplot(122, polar=polar_side)
        
        if vec:
            qkey = QUANTITIES[quantity]
            for f in vec:
                vals = _quantity_values(f, quantity)
                vals = vals[np.isfinite(vals)]
                
                # Apply filter
                if filter_type != "None" and qkey in filter_type:
                    mask = (vals >= filter_min) & (vals <= filter_max)
                    vals = vals[mask]
                
                if len(vals) == 0:
                    continue
                    
                # Detect and mark outliers
                outlier_mask = np.zeros(len(vals), dtype=bool)
                if show_outliers:
                    outlier_mask = self._detect_outliers(vals)
                
                if qkey == "angle":
                    self.ax_main.hist(vals, bins=36, range=(0, 360), alpha=0.5, label=f.name)
                    if show_outliers and outlier_mask.any():
                        self.ax_main.hist(vals[outlier_mask], bins=36, range=(0, 360), 
                                        alpha=0.8, color='red', linestyle='--', label=f"{f.name} outliers")
                else:
                    self.ax_main.hist(vals, bins=30, alpha=0.5, label=f.name)
                    if show_outliers and outlier_mask.any():
                        self.ax_main.hist(vals[outlier_mask], bins=30, 
                                        alpha=0.8, color='red', linestyle='--')
            self.ax_main.set_title(f"{quantity} (all checked vector files)" + 
                                  (f" - Filtered: {filter_type}" if filter_type != "None" else ""))
            self.ax_main.set_xlabel(quantity)
            self.ax_main.legend(fontsize=7)
            if polar_side:
                for f in vec:
                    ang = np.deg2rad(_quantity_values(f, quantity))
                    ang = ang[np.isfinite(ang)]
                    if len(ang):
                        self.ax_side.hist(ang, bins=36, range=(0, 2 * np.pi), alpha=0.4, label=f.name)
                self.ax_side.set_title("Angle rose")
            else:
                for f in vec:
                    self.ax_side.scatter(f.column("dx_px"), f.column("dy_px"), s=8, alpha=0.5, label=f.name)
                self.ax_side.axhline(0, color="k", lw=0.5)
                self.ax_side.axvline(0, color="k", lw=0.5)
                self.ax_side.set_xlabel("dx (px)")
                self.ax_side.set_ylabel("dy (px)")
                self.ax_side.set_title("Displacement (dx, dy)")
                self.ax_side.set_aspect("equal")
        
        # MSD plots
        if msd:
            for f in msd:
                tau_col = f.find_column("tau_") or "lag_frames"
                msd_col = f.find_column("msd_")
                tau = f.column(tau_col)
                m = f.column(msd_col)
                series_names = list(dict.fromkeys(f.raw_column("series")))
                for series in series_names:
                    sel = np.array([s == series for s in f.raw_column("series")])
                    t, mm = tau[sel], m[sel]
                    ok = np.isfinite(t) & np.isfinite(mm) & (t > 0) & (mm > 0)
                    if ok.any():
                        self.ax_main.loglog(t[ok], mm[ok], ".-", label=f"{f.name}:{series}")
            self.ax_main.set_xlabel("lag (tau)")
            self.ax_main.set_ylabel("MSD")
            self.ax_main.set_title("MSD curves")
            self.ax_main.legend(fontsize=7)
            names, alphas = [], []
            for f in msd:
                _, st = summarize(f)
                for n in st:
                    names.append(f"{f.name}:{n}")
                    alphas.append(st[n]["alpha"])
            self.ax_side.bar(names, alphas)
            self.ax_side.axhline(1.0, color="k", lw=0.7, ls="--")
            self.ax_side.set_ylabel("alpha")
            self.ax_side.set_title("MSD exponent per series")
            self.ax_side.tick_params(axis="x", labelrotation=45, labelsize=6)
        # MSD tracks plots
        elif trk:
            for f in trk:
                c = f.find_column("d_")
                if c:
                    self.ax_main.hist(f.column(c), bins=20, alpha=0.5, label=f.name)
            self.ax_main.set_xlabel("D")
            self.ax_main.set_title("Per-track diffusion coefficient")
            self.ax_main.legend(fontsize=7)
            for f in trk:
                c = f.find_column("alpha")
                if c:
                    self.ax_side.hist(f.column(c), bins=20, alpha=0.5, label=f.name)
            self.ax_side.set_xlabel("alpha")
            self.ax_side.set_title("Per-track MSD exponent")
        else:
            self.ax_main.set_title("Check at least one CSV to plot")
        
        self.fig.tight_layout()
        self.canvas.draw()

    def _plot_by_particle_track(self, files, quantity, filter_info=None):
        """Plot data organized by particle or track ID."""
        vec = [f for f in files if f.kind == KIND_VECTORS]
        filter_type = filter_info.get('type', 'None') if filter_info else 'None'
        trk = [f for f in files if f.kind == KIND_MSD_TRACKS]
        trajectories = [f for f in files if f.kind == KIND_TRAJECTORIES]
        
        self.fig.clear()
        
        # For particle vectors, show per-particle statistics
        if vec:
            # Create subplots for different particles
            particle_ids = set()
            for f in vec:
                if "particlev" in f.name.lower():
                    try:
                        ids = f.column("particle_id")
                        particle_ids.update([int(x) for x in ids if x != 0])
                    except:
                        pass
            
            n_particles = len(particle_ids)
            if n_particles > 0:
                # Show histogram of magnitudes per particle
                self.ax_main = self.fig.add_subplot(111)
                
                qkey = QUANTITIES.get(quantity, "magnitude_px")
                
                for f in vec:
                    if "particlev" in f.name.lower():
                        try:
                            ids = f.column("particle_id")
                            vals = _quantity_values(f, quantity)
                            
                            for pid in sorted(set([int(x) for x in ids if x != 0]))[:10]:  # Limit to first 10
                                mask = [int(x) == pid for x in ids]
                                particle_vals = vals[mask]
                                particle_vals = particle_vals[np.isfinite(particle_vals)]
                                if len(particle_vals) > 0:
                                    self.ax_main.plot(particle_vals, '.', alpha=0.6, label=f"Particle {pid}")
                        except:
                            pass
                
                self.ax_main.set_title(f"{quantity} by Particle (first 10)")
                self.ax_main.set_xlabel("Index")
                self.ax_main.set_ylabel(quantity)
                if n_particles <= 10:
                    self.ax_main.legend(fontsize=6)
        
        elif trk:
            # For MSD tracks, show per-track D and alpha
            self.ax_main = self.fig.add_subplot(121)
            self.ax_side = self.fig.add_subplot(122)
            
            for f in trk:
                try:
                    track_ids = f.raw_column("id")
                    d_col = f.find_column("d_")
                    alpha_col = f.find_column("alpha")
                    
                    if d_col:
                        d_vals = f.column(d_col)
                        for tid in sorted(set(track_ids))[:15]:
                            mask = [x == tid for x in track_ids]
                            d_val = d_vals[mask]
                            if len(d_val) > 0 and np.isfinite(d_val).any():
                                self.ax_main.plot([tid], [np.nanmean(d_val[np.isfinite(d_val)])], 'o', alpha=0.7)
                        self.ax_main.set_title("D by Track")
                        self.ax_main.set_xlabel("Track ID")
                        self.ax_main.set_ylabel("D")
                    
                    if alpha_col:
                        alpha_vals = f.column(alpha_col)
                        for tid in sorted(set(track_ids))[:15]:
                            mask = [x == tid for x in track_ids]
                            alpha_val = alpha_vals[mask]
                            if len(alpha_val) > 0 and np.isfinite(alpha_val).any():
                                self.ax_side.plot([tid], [np.nanmean(alpha_val[np.isfinite(alpha_val)])], 'o', alpha=0.7)
                        self.ax_side.set_title("Alpha by Track")
                        self.ax_side.set_xlabel("Track ID")
                        self.ax_side.set_ylabel("Alpha")
                except:
                    pass
        
        elif trajectories:
            # For trajectories, show per-track positions
            self.ax_main = self.fig.add_subplot(111)
            for f in trajectories:
                try:
                    track_ids = f.raw_column("id")
                    x = f.column("x_px")
                    y = f.column("y_px")
                    
                    for tid in sorted(set(track_ids))[:10]:
                        mask = [x == tid for x in track_ids]
                        self.ax_main.plot(x[mask], y[mask], '.--', alpha=0.7, label=f"Track {tid}")
                    
                    self.ax_main.set_title("Trajectories (first 10 tracks)")
                    self.ax_main.set_xlabel("X (px)")
                    self.ax_main.set_ylabel("Y (px)")
                    self.ax_main.set_aspect("equal")
                    if len(set(track_ids)) <= 10:
                        self.ax_main.legend(fontsize=6)
                except:
                    pass
        
        else:
            self.ax_main = self.fig.add_subplot(111)
            self.ax_main.set_title("No particle/track data available\n(Load particle vectors, MSD tracks, or trajectories)")
        
        self.fig.tight_layout()
        self.canvas.draw()

    def _plot_statistical_comparison(self, files, quantity, filter_info=None):
        """Compare statistics across multiple files."""
        self.fig.clear()
        self.ax_main = self.fig.add_subplot(111)
        
        vec = [f for f in files if f.kind == KIND_VECTORS]
        msd = [f for f in files if f.kind == KIND_MSD]
        trk = [f for f in files if f.kind == KIND_MSD_TRACKS]
        
        if vec:
            # Compare mean magnitude across files
            means = []
            labels = []
            for f in vec:
                vals = _quantity_values(f, quantity)
                vals = vals[np.isfinite(vals)]
                if len(vals) > 0:
                    means.append(np.mean(vals))
                    labels.append(f.name)
            
            if means:
                self.ax_main.bar(labels, means)
                self.ax_main.set_title(f"Mean {quantity} per File")
                self.ax_main.set_ylabel(f"Mean {quantity}")
                self.ax_main.tick_params(axis="x", labelrotation=45, labelsize=8)
        
        elif msd:
            # Compare MSD last values
            last_vals = []
            labels = []
            for f in msd:
                msd_col = f.find_column("msd_")
                if msd_col:
                    m = f.column(msd_col)
                    finite_m = m[np.isfinite(m)]
                    if len(finite_m) > 0:
                        last_vals.append(finite_m[-1])
                        labels.append(f.name)
            
            if last_vals:
                self.ax_main.bar(labels, last_vals)
                self.ax_main.set_title("MSD Last Value per File")
                self.ax_main.set_ylabel("MSD")
                self.ax_main.tick_params(axis="x", labelrotation=45, labelsize=8)
        
        elif trk:
            # Compare D and alpha
            d_means = []
            alpha_means = []
            labels = []
            for f in trk:
                d_col = f.find_column("d_")
                alpha_col = f.find_column("alpha")
                if d_col:
                    d_means.append(np.nanmean(f.column(d_col)))
                else:
                    d_means.append(np.nan)
                if alpha_col:
                    alpha_means.append(np.nanmean(f.column(alpha_col)))
                else:
                    alpha_means.append(np.nan)
                labels.append(f.name)
            
            x = np.arange(len(labels))
            width = 0.35
            self.ax_main.bar(x - width/2, d_means, width, label='D')
            self.ax_main.bar(x + width/2, alpha_means, width, label='Alpha')
            self.ax_main.set_title("D and Alpha Comparison")
            self.ax_main.set_xticks(x)
            self.ax_main.set_xticklabels(labels, rotation=45, fontsize=8)
            self.ax_main.legend()
        
        else:
            self.ax_main.set_title("No data to compare")
        
        self.fig.tight_layout()
        self.canvas.draw()

    def _plot_time_series(self, files, quantity, filter_info=None):
        """Plot time-series data for trajectories or MSD."""
        self.fig.clear()
        self.ax_main = self.fig.add_subplot(111)
        
        trajectories = [f for f in files if f.kind == KIND_TRAJECTORIES]
        msd = [f for f in files if f.kind == KIND_MSD]
        
        if trajectories:
            # Plot trajectory positions over time
            for f in trajectories:
                try:
                    track_ids = f.raw_column("id")
                    frames = f.column("frame")
                    x = f.column("x_px")
                    y = f.column("y_px")
                    
                    for tid in sorted(set(track_ids))[:5]:
                        mask = [x == tid for x in track_ids]
                        self.ax_main.plot(frames[mask], x[mask], '-', alpha=0.7, label=f"Track {tid} X")
                        self.ax_main.plot(frames[mask], y[mask], '--', alpha=0.7)
                    
                    self.ax_main.set_title("Position vs Frame (first 5 tracks)")
                    self.ax_main.set_xlabel("Frame")
                    self.ax_main.set_ylabel("Position (px)")
                    self.ax_main.legend(fontsize=6)
                except:
                    pass
        
        elif msd:
            # Plot MSD vs tau for all series
            for f in msd:
                tau_col = f.find_column("tau_") or "lag_frames"
                msd_col = f.find_column("msd_")
                if tau_col and msd_col:
                    tau = f.column(tau_col)
                    m = f.column(msd_col)
                    series_names = list(dict.fromkeys(f.raw_column("series")))
                    
                    for series in series_names:
                        sel = np.array([s == series for s in f.raw_column("series")])
                        t, mm = tau[sel], m[sel]
                        ok = np.isfinite(t) & np.isfinite(mm) & (t > 0) & (mm > 0)
                        if ok.any():
                            self.ax_main.loglog(t[ok], mm[ok], '-', label=f"{f.name}:{series}")
                    
                    self.ax_main.set_title("MSD vs Tau")
                    self.ax_main.set_xlabel("Tau")
                    self.ax_main.set_ylabel("MSD")
                    self.ax_main.legend(fontsize=7)
        
        else:
            self.ax_main.set_title("No time-series data available")
        
        self.fig.tight_layout()
        self.canvas.draw()

    def _plot_distribution_analysis(self, files, quantity, filter_info=None):
        """Analyze distributions of selected quantities."""
        self.fig.clear()
        self.ax_main = self.fig.add_subplot(121)
        self.ax_side = self.fig.add_subplot(122)
        
        vec = [f for f in files if f.kind == KIND_VECTORS]
        
        if vec and quantity in QUANTITIES:
            # Collect all values from all files
            all_vals = []
            labels = []
            
            for f in vec:
                vals = _quantity_values(f, quantity)
                vals = vals[np.isfinite(vals)]
                if len(vals) > 0:
                    all_vals.append(vals)
                    labels.append(f.name)
            
            if all_vals:
                # Combined histogram
                self.ax_main.hist(all_vals, bins=30, alpha=0.5, label=labels)
                self.ax_main.set_title(f"{quantity} Distribution (combined)")
                self.ax_main.set_xlabel(quantity)
                self.ax_main.legend(fontsize=7)
                
                # Boxplot
                self.ax_side.boxplot(all_vals, labels=labels)
                self.ax_side.set_title(f"{quantity} Boxplot")
                self.ax_side.set_ylabel(quantity)
                self.ax_side.tick_params(axis="x", labelrotation=45, labelsize=8)
        
        else:
            self.ax_main.set_title("Select vector files and a quantity for distribution analysis")
        
        self.fig.tight_layout()
        self.canvas.draw()

    def compute_correlation(self):
        """Compute and display correlation matrix between quantities."""
        files = self.selected_files()
        vec = [f for f in files if f.kind == KIND_VECTORS]
        msd = [f for f in files if f.kind == KIND_MSD]
        trk = [f for f in files if f.kind == KIND_MSD_TRACKS]
        trajectories = [f for f in files if f.kind == KIND_TRAJECTORIES]
        
        if not vec and not msd and not trk and not trajectories:
            self.status.setText("No files selected for correlation")
            return
        
        # Create dialog to select quantities for correlation
        from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFormLayout, QVBoxLayout
        
        dlg = QDialog(self)
        dlg.setWindowTitle("Correlation Matrix")
        dlg.setMinimumWidth(400)
        
        layout = QVBoxLayout(dlg)
        form = QFormLayout()
        
        # Get available quantities
        available = []
        if vec:
            available.extend(["magnitude_px", "magnitude_nm", "angle_deg_clockwise_from_right", "dx_px", "dy_px"])
        if trk:
            d_col = trk[0].find_column("d_")
            alpha_col = trk[0].find_column("alpha")
            if d_col:
                available.append("D")
            if alpha_col:
                available.append("alpha")
        
        if not available:
            self.status.setText("No numeric quantities available for correlation")
            return
        
        # Let user select 2-5 quantities
        self.correlation_quantities = []
        for q in available[:5]:  # Limit to 5 for UI simplicity
            cb = QCheckBox(q)
            cb.setChecked(True)
            form.addRow(cb)
            self.correlation_quantities.append((q, cb))
        
        layout.addLayout(form)
        
        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        layout.addWidget(btns)
        
        if dlg.exec() == QDialog.Accepted:
            selected_qty = [qty for qty, cb in self.correlation_quantities if cb.isChecked()]
            if len(selected_qty) < 2:
                self.status.setText("Select at least 2 quantities for correlation")
                return
            
            self._compute_and_show_correlation(files, selected_qty)

    def _compute_and_show_correlation(self, files, quantities):
        """Compute correlation matrix and show as heatmap."""
        from scipy.stats import pearsonr
        
        # Collect data for each quantity across all selected files
        data_dict = {}
        labels = []
        
        for f in files:
            if f.kind == KIND_VECTORS:
                for qty in quantities:
                    if qty in QUANTITIES.values():
                        key = list(QUANTITIES.keys())[list(QUANTITIES.values()).index(qty)]
                        vals = _quantity_values(f, key)
                        vals = vals[np.isfinite(vals)]
                        if len(vals) > 0:
                            if qty not in data_dict:
                                data_dict[qty] = []
                            data_dict[qty].append(vals)
                            labels.append(f.name)
                    elif qty in ["dx_px", "dy_px", "angle_deg_clockwise_from_right"]:
                        # For these, get directly from column
                        try:
                            vals = f.column(qty)
                            vals = vals[np.isfinite(vals)]
                            if len(vals) > 0:
                                if qty not in data_dict:
                                    data_dict[qty] = []
                                data_dict[qty].append(vals)
                        except:
                            pass
            
            elif f.kind == KIND_MSD_TRACKS:
                for qty in quantities:
                    if qty == "D":
                        d_col = f.find_column("d_")
                        if d_col:
                            vals = f.column(d_col)
                            vals = vals[np.isfinite(vals)]
                            if len(vals) > 0:
                                if qty not in data_dict:
                                    data_dict[qty] = []
                                data_dict[qty].append(vals)
                    elif qty == "alpha":
                        alpha_col = f.find_column("alpha")
                        if alpha_col:
                            vals = f.column(alpha_col)
                            vals = vals[np.isfinite(vals)]
                            if len(vals) > 0:
                                if qty not in data_dict:
                                    data_dict[qty] = []
                                data_dict[qty].append(vals)
        
        if len(data_dict) < 2:
            self.status.setText("Not enough data for correlation")
            return
        
        # Compute mean for each quantity
        means = {}
        for qty, all_vals in data_dict.items():
            concatenated = np.concatenate(all_vals)
            means[qty] = np.mean(concatenated)
        
        # Create correlation matrix
        n = len(quantities)
        corr_matrix = np.eye(n)
        
        for i, qty1 in enumerate(quantities):
            for j, qty2 in enumerate(quantities):
                if i < j and qty1 in means and qty2 in means:
                    try:
                        # Use concatenated data for correlation
                        vals1 = np.concatenate(data_dict[qty1])
                        vals2 = np.concatenate(data_dict[qty2])
                        min_len = min(len(vals1), len(vals2))
                        if min_len > 1:
                            r, _ = pearsonr(vals1[:min_len], vals2[:min_len])
                            corr_matrix[i, j] = r
                            corr_matrix[j, i] = r
                    except:
                        corr_matrix[i, j] = 0
                        corr_matrix[j, i] = 0
        
        # Show correlation matrix as heatmap
        self.fig.clear()
        self.ax_main = self.fig.add_subplot(111)
        cax = self.ax_main.imshow(corr_matrix, vmin=-1, vmax=1, cmap='RdYlBu')
        self.fig.colorbar(cax, ax=self.ax_main)
        self.ax_main.set_xticks(range(len(quantities)))
        self.ax_main.set_yticks(range(len(quantities)))
        self.ax_main.set_xticklabels(quantities, rotation=45, fontsize=8)
        self.ax_main.set_yticklabels(quantities, fontsize=8)
        self.ax_main.set_title("Correlation Matrix (Pearson)")
        
        # Add values
        for i in range(len(quantities)):
            for j in range(len(quantities)):
                self.ax_main.text(j, i, f'{corr_matrix[i, j]:.2f}',
                                  ha="center", va="center", fontsize=8, color='black' if abs(corr_matrix[i, j]) < 0.5 else 'white')
        
        self.fig.tight_layout()
        self.canvas.draw()
        self.status.setText(f"Correlation matrix computed for {len(quantities)} quantities")

    def export_by_particle(self):
        """Export data organized by particle or track."""
        files = self.selected_files()
        vec = [f for f in files if f.kind == KIND_VECTORS and "particlev" in f.name.lower()]
        trk = [f for f in files if f.kind == KIND_MSD_TRACKS]
        trajectories = [f for f in files if f.kind == KIND_TRAJECTORIES]
        
        if not vec and not trk and not trajectories:
            self.status.setText("No particle/track data to export")
            return
        
        # Create dialog to select what to export
        from PySide6.QtWidgets import QDialog, QDialogButtonBox, QVBoxLayout, QLabel
        
        dlg = QDialog(self)
        dlg.setWindowTitle("Export by Particle/Track")
        dlg.setMinimumWidth(300)
        
        layout = QVBoxLayout(dlg)
        layout.addWidget(QLabel("Select data type to export:"))
        
        self.export_options = []
        if vec:
            btn_vec = QPushButton("Particle Vectors (per particle)")
            btn_vec.clicked.connect(lambda: self._export_particle_vectors(vec))
            layout.addWidget(btn_vec)
            self.export_options.append(("particle_vectors", btn_vec))
        
        if trk:
            btn_trk = QPushButton("MSD Tracks (per track)")
            btn_trk.clicked.connect(lambda: self._export_msd_tracks(trk))
            layout.addWidget(btn_trk)
            self.export_options.append(("msd_tracks", btn_trk))
        
        if trajectories:
            btn_traj = QPushButton("Trajectories (per track)")
            btn_traj.clicked.connect(lambda: self._export_trajectories(trajectories))
            layout.addWidget(btn_traj)
            self.export_options.append(("trajectories", btn_traj))
        
        dlg.exec()

    def _export_particle_vectors(self, files):
        """Export particle vectors organized by particle ID."""
        path = save_dialog(self, "analyticum_particles", "Save particle data",
                          "particle_data.csv", "CSV Files (*.csv)")[0]
        if not path:
            return
        if not path.lower().endswith(".csv"):
            path += ".csv"
        
        with open(path, 'w', newline='') as fh:
            w = csv.writer(fh)
            # Header
            w.writerow(["file", "particle_id", "x_px", "y_px", "dx_px", "dy_px", 
                       "magnitude_px", "magnitude_nm", "angle_deg"])
            
            for f in files:
                try:
                    pids = f.column("particle_id")
                    x = f.column("x_px")
                    y = f.column("y_px")
                    dx = f.column("dx_px")
                    dy = f.column("dy_px")
                    mag_px = f.column("magnitude_px")
                    mag_nm = f.column("magnitude_nm")
                    angle = f.column("angle_deg_clockwise_from_right")
                    
                    for i in range(len(pids)):
                        w.writerow([f.name, int(pids[i]), x[i], y[i], dx[i], dy[i],
                                   mag_px[i], mag_nm[i], angle[i]])
                except:
                    pass
        
        self.status.setText(f"Particle data exported to {path}")

    def _export_msd_tracks(self, files):
        """Export MSD track data organized by track ID."""
        path = save_dialog(self, "analyticum_tracks", "Save track data",
                          "track_data.csv", "CSV Files (*.csv)")[0]
        if not path:
            return
        if not path.lower().endswith(".csv"):
            path += ".csv"
        
        with open(path, 'w', newline='') as fh:
            w = csv.writer(fh)
            # Header - get all columns
            all_cols = []
            for f in files:
                all_cols.extend(f.header)
            all_cols = list(dict.fromkeys(all_cols))
            w.writerow(["file", "track_id"] + all_cols)
            
            for f in files:
                try:
                    track_ids = f.raw_column("id")
                    for row_idx, row in enumerate(f.rows):
                        tid = track_ids[row_idx] if row_idx < len(track_ids) else "unknown"
                        w.writerow([f.name, tid] + row)
                except:
                    pass
        
        self.status.setText(f"Track data exported to {path}")

    def _export_trajectories(self, files):
        """Export trajectory data organized by track ID."""
        path = save_dialog(self, "analyticum_trajectories", "Save trajectory data",
                          "trajectory_data.csv", "CSV Files (*.csv)")[0]
        if not path:
            return
        if not path.lower().endswith(".csv"):
            path += ".csv"
        
        with open(path, 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(["file", "track_id", "frame", "x_px", "y_px"])
            
            for f in files:
                try:
                    track_ids = f.raw_column("id")
                    frames = f.column("frame")
                    x = f.column("x_px")
                    y = f.column("y_px")
                    
                    for i in range(len(track_ids)):
                        w.writerow([f.name, track_ids[i], frames[i], x[i], y[i]])
                except:
                    pass
        
        self.status.setText(f"Trajectory data exported to {path}")

    def auto_fit_plot(self):
        """Auto-adjust plot size based on content."""
        # Count the number of files and data series to determine appropriate size
        files = self.analysis_files
        vec = [f for f in files if f.kind == KIND_VECTORS]
        msd = [f for f in files if f.kind == KIND_MSD]
        trk = [f for f in files if f.kind == KIND_MSD_TRACKS]
        
        # Calculate base size based on content
        n_series = len(files)
        
        # Base sizes
        base_width = 10
        base_height = 6
        
        # Adjust based on number of files
        if n_series <= 2:
            width = base_width
            height = base_height
        elif n_series <= 5:
            width = base_width + 2
            height = base_height + 1
        elif n_series <= 10:
            width = base_width + 4
            height = base_height + 2
        else:
            width = base_width + 6
            height = base_height + 3
        
        # Special cases
        if msd:
            # MSD plots may need more height for legends
            height += 1
        
        if vec and self.combo_quantity.currentText() == "Angle (deg)":
            # Angle plots with rose may need more space
            width += 2
        
        # Update figure size
        self.fig_width = width
        self.fig_height = height
        self._recreate_figure()
        self._refresh()
        
        self.status.setText(f"Auto-adjusted to {width}\"x{height}\" inches")

    def adjust_plot_size(self):
        """Open dialog to adjust plot size and DPI."""
        from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFormLayout, QVBoxLayout, QLabel
        
        dlg = QDialog(self)
        dlg.setWindowTitle("Adjust Plot Size")
        dlg.setMinimumWidth(300)
        
        layout = QVBoxLayout(dlg)
        form = QFormLayout()
        
        # Width
        self.temp_width = QDoubleSpinBox()
        self.temp_width.setRange(4, 20)
        self.temp_width.setValue(self.fig_width)
        self.temp_width.setSingleStep(0.5)
        self.temp_width.setSuffix(" in")
        form.addRow(QLabel("Width (inches):"), self.temp_width)
        
        # Height
        self.temp_height = QDoubleSpinBox()
        self.temp_height.setRange(2, 15)
        self.temp_height.setValue(self.fig_height)
        self.temp_height.setSingleStep(0.5)
        self.temp_height.setSuffix(" in")
        form.addRow(QLabel("Height (inches):"), self.temp_height)
        
        # DPI
        self.temp_dpi = QSpinBox()
        self.temp_dpi.setRange(50, 300)
        self.temp_dpi.setValue(self.fig_dpi)
        self.temp_dpi.setSuffix(" dpi")
        form.addRow(QLabel("Resolution (DPI):"), self.temp_dpi)
        
        layout.addLayout(form)
        layout.addWidget(QLabel("Current: {}x{} in @ {} dpi".format(
            self.fig_width, self.fig_height, self.fig_dpi)))
        
        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.Reset)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        btns.button(QDialogButtonBox.Reset).clicked.connect(self._reset_plot_size)
        layout.addWidget(btns)
        
        if dlg.exec() == QDialog.Accepted:
            self.fig_width = self.temp_width.value()
            self.fig_height = self.temp_height.value()
            self.fig_dpi = self.temp_dpi.value()
            self._recreate_figure()
            self._refresh()

    def _recreate_figure(self):
        """Recreate figure with new size."""
        old_fig = self.fig
        self.fig = Figure(figsize=(self.fig_width, self.fig_height), dpi=self.fig_dpi)
        self.canvas.figure = self.fig
        # Clear old figure to free memory
        import matplotlib.pyplot as plt
        plt.close(old_fig)
        self.canvas.draw()

    def _reset_plot_size(self):
        """Reset to default plot size."""
        self.temp_width.setValue(10)
        self.temp_height.setValue(6)
        self.temp_dpi.setValue(110)

    def generate_report(self):
        """Generate a comprehensive analysis report."""
        files = self.selected_files()
        if not files:
            self.status.setText("No files selected for report")
            return
        
        path = save_dialog(self, "analyticum_report", "Save report",
                          "analyticum_report.txt", "Text Files (*.txt)")[0]
        if not path:
            return
        if not path.lower().endswith(".txt"):
            path += ".txt"
        
        with open(path, 'w') as fh:
            fh.write("=" * 80 + "\n")
            fh.write("PREPARATRIUM ANALYTICUM REPORT\n")
            fh.write("=" * 80 + "\n\n")
            
            fh.write(f"Generated: {os.path.basename(path)}\n")
            fh.write(f"Files analyzed: {len(files)}\n\n")
            
            # Summary by type
            types = {}
            for f in files:
                types[f.kind] = types.get(f.kind, 0) + 1
            
            fh.write("-" * 40 + "\n")
            fh.write("FILE SUMMARY\n")
            fh.write("-" * 40 + "\n\n")
            
            for kind, count in types.items():
                fh.write(f"{kind}: {count} file(s)\n")
            fh.write("\n")
            
            # Detailed statistics
            rows = stats_table(files) if files else []
            if rows:
                fh.write("-" * 40 + "\n")
                fh.write("STATISTICS\n")
                fh.write("-" * 40 + "\n\n")
                
                # Header
                keys = list(rows[0].keys())
                fh.write(" | ".join(keys) + "\n")
                fh.write("-" * 80 + "\n")
                
                # Data
                for row in rows:
                    fh.write(" | ".join([f"{row.get(k, 'N/A'):.4g}" if isinstance(row.get(k), float) else str(row.get(k, 'N/A')) for k in keys]) + "\n")
            
            fh.write("\n")
            
            # Analysis mode info
            fh.write("-" * 40 + "\n")
            fh.write("ANALYSIS MODES AVAILABLE\n")
            fh.write("-" * 40 + "\n\n")
            fh.write("- Overview: Standard histograms and plots\n")
            fh.write("- By Particle/Track: Per-entity analysis\n")
            fh.write("- Statistical Comparison: Compare metrics across files\n")
            fh.write("- Time Series: Temporal evolution\n")
            fh.write("- Distribution Analysis: Combined histograms and boxplots\n")
            fh.write("\n")
            
            # File details
            fh.write("-" * 40 + "\n")
            fh.write("FILE DETAILS\n")
            fh.write("-" * 40 + "\n\n")
            
            for f in files:
                fh.write(f"File: {f.name}\n")
                fh.write(f"  Type: {f.kind}\n")
                fh.write(f"  Path: {f.path}\n")
                fh.write(f"  Columns: {len(f.header)}\n")
                fh.write(f"  Rows: {len(f.rows)}\n")
                
                # Show first few header columns
                if len(f.header) > 0:
                    fh.write(f"  Header: {', '.join(f.header[:5])}")
                    if len(f.header) > 5:
                        fh.write(f" ... (+{len(f.header) - 5} more)")
                    fh.write("\n")
                fh.write("\n")
            
            fh.write("=" * 80 + "\n")
        
        self.status.setText(f"Report generated: {path}")

    # ------------------------------------------------------------
    def export_stats(self):
        files = self.selected_files()
        if not files:
            self.status.setText("Nothing to export: check at least one CSV")
            return
        rows = stats_table(files)
        path = save_dialog(self, "analyticum_stats", "Save statistics CSV",
                           "analyticum_stats.csv", "CSV Files (*.csv)")[0]
        if not path:
            return
        if not path.lower().endswith(".csv"):
            path += ".csv"
        keys = list(rows[0].keys()) if rows else []
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(keys)
            for row in rows:
                w.writerow([row.get(k, "") for k in keys])
        self.status.setText(f"Stats exported to {path}")
