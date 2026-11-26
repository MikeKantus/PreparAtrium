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
    QCheckBox, QComboBox, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QListWidget,
    QListWidgetItem, QPushButton, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout,
    QWidget,
)

from preparatrium.core.analyticum import (
    KIND_MSD, KIND_MSD_TRACKS, KIND_VECTORS, load_many, stats_table, summarize,
)
from preparatrium.gui.widgets.file_dialogs import save_dialog, open_files_dialog
from preparatrium.gui.styles.app_theme import section_title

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
        self.files = []

        self.list = QListWidget()
        self.list.itemChanged.connect(self._refresh)
        self.btn_add = QPushButton("Add CSV(s)...")
        self.btn_remove = QPushButton("Remove selected")
        self.btn_clear = QPushButton("Clear all")
        self.btn_export = QPushButton("Export stats CSV...")
        self.btn_add.clicked.connect(self.add_csvs)
        self.btn_remove.clicked.connect(self.remove_selected)
        self.btn_clear.clicked.connect(self.clear_all)
        self.btn_export.clicked.connect(self.export_stats)

        self.combo_quantity = QComboBox()
        self.combo_quantity.addItems(list(QUANTITIES))
        self.combo_quantity.currentTextChanged.connect(self._refresh)
        self.status = QLabel("Load CSVs exported from MoviTrack (vector field / particle vectors / MSD)")

        self.fig = Figure(figsize=(9, 5), dpi=110)
        self.canvas = FigureCanvas(self.fig)
        self.ax_main = self.fig.add_subplot(121)
        self.ax_side = self.fig.add_subplot(122)

        self.table = QTableWidget(0, len(STAT_COLUMNS))
        self.table.setHorizontalHeaderLabels([label for _, label in STAT_COLUMNS])

        left = QVBoxLayout()
        left.addWidget(section_title("Loaded CSVs (check = include in analysis)"))
        left.addWidget(self.list, 1)
        row = QHBoxLayout()
        row.addWidget(self.btn_add)
        row.addWidget(self.btn_remove)
        row.addWidget(self.btn_clear)
        left.addLayout(row)
        left.addWidget(self.status)

        right = QVBoxLayout()
        qrow = QHBoxLayout()
        qrow.addWidget(QLabel("Quantity:"))
        qrow.addWidget(self.combo_quantity, 1)
        right.addLayout(qrow)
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
            item = QListWidgetItem(f"{lc.name}  [{lc.kind}]")
            item.setData(Qt.UserRole, lc)
            item.setToolTip(0, lc.path)
            item.setCheckState(Qt.Checked)
            self.list.addItem(item)
            self.files.append(lc)
        msg = f"Loaded {len(loaded)} CSV(s)"
        for p, e in errors:
            msg += f"; skipped {os.path.basename(p)} ({e})"
        self.status.setText(msg)
        self._refresh()

    def remove_selected(self):
        for item in self.list.selectedItems():
            lc = item.data(Qt.UserRole)
            if lc in self.files:
                self.files.remove(lc)
            self.list.takeItem(self.list.row(item))
        self._refresh()

    def clear_all(self):
        self.list.clear()
        self.files = []
        self._refresh()

    def selected_files(self):
        out = []
        for i in range(self.list.count()):
            item = self.list.item(i)
            if item.checkState() == Qt.Checked:
                out.append(item.data(Qt.UserRole))
        return out

    # ------------------------------------------------------------
    def _refresh(self, *_):
        files = self.selected_files()
        self.combo_quantity.setEnabled(any(f.kind == KIND_VECTORS for f in files))
        self._fill_table(files)
        self._plot(files)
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
                self.table.setItem(r, c, QTableWidgetItem(str(val)))
        self.table.resizeColumnsToContents()

    def _plot(self, files):
        quantity = self.combo_quantity.currentText()
        vec = [f for f in files if f.kind == KIND_VECTORS]
        msd = [f for f in files if f.kind == KIND_MSD]
        trk = [f for f in files if f.kind == KIND_MSD_TRACKS]
        polar_side = bool(vec) and QUANTITIES[quantity] == "angle"
        self.fig.clear()
        self.ax_main = self.fig.add_subplot(121)
        self.ax_side = self.fig.add_subplot(122, polar=polar_side)
        if vec:
            qkey = QUANTITIES[quantity]
            for f in vec:
                vals = _quantity_values(f, quantity)
                vals = vals[np.isfinite(vals)]
                if len(vals) == 0:
                    continue
                if qkey == "angle":
                    self.ax_main.hist(vals, bins=36, range=(0, 360), alpha=0.5, label=f.name)
                else:
                    self.ax_main.hist(vals, bins=30, alpha=0.5, label=f.name)
            self.ax_main.set_title(f"{quantity} (all checked vector files)")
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
        elif msd:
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
