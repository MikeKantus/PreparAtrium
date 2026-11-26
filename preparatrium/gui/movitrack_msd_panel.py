"""MSD / tracking panel embedded in the MoviTrack mask editor."""
import csv
import os

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QGridLayout, QGroupBox, QHBoxLayout,
    QLabel, QMessageBox, QProgressDialog, QPushButton, QSpinBox, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget, QApplication,
)

from preparatrium.gui.widgets.file_dialogs import save_dialog
from preparatrium.core.movitrack.msd import analyze, motion_type
from preparatrium.core.movitrack.tracking import (
    extract_objects,
    flow_tracers,
    join_tracks,
    link_objects,
)

COLORS = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#a65628", "#f781bf"]


class MsdPanel(QWidget):
    """Track objects of the per-frame masks (centroid and influence area) and fit D and alpha."""

    changed = Signal()  # tracks or selection changed; the editor redraws trajectories

    def __init__(self, editor):
        super().__init__()
        self.ed = editor
        self.tracks = []
        self.tracers = []
        self.res_obj = None
        self.res_tr = None
        self._next_id = 0

        def spin(lo, hi, val):
            s = QSpinBox()
            s.setRange(lo, hi)
            s.setValue(val)
            return s

        n = editor.n_frames
        self.cb_source = QComboBox()
        self.cb_source.addItems(["Centroid", "Influence-area centroid"])
        self.sp_radius = spin(0, 100, 5)
        self.sp_minarea = spin(1, 100000, 20)
        self.sp_maxdisp = spin(1, 500, 20)
        self.sp_maxgap = spin(0, 50, 3)
        self.sp_minlen = spin(3, 1000, 5)
        self.sp_fit = spin(10, 100, 25)
        self.sp_maxlag = spin(3, max(3, n - 1), min(30, max(3, n // 2)))
        self.check_drift = QCheckBox("Subtract common drift (needs >= 3 objects)")
        self.check_show = QCheckBox("Show trajectories on image")
        self.check_show.setChecked(True)
        self.sp_spacing = spin(2, 100, 8)
        self.sp_reseed = spin(0, 1000, 10)

        grid = QGridLayout()
        rows = [
            ("Position source", self.cb_source), ("Influence radius (px)", self.sp_radius),
            ("Min object area (px)", self.sp_minarea), ("Max displacement (px/frame)", self.sp_maxdisp),
            ("Max gap (frames)", self.sp_maxgap), ("Min track points", self.sp_minlen),
            ("Fit lags (% of track)", self.sp_fit), ("Max lag (frames)", self.sp_maxlag),
        ]
        for r, (text, w) in enumerate(rows):
            grid.addWidget(QLabel(text), r // 2, (r % 2) * 2)
            grid.addWidget(w, r // 2, (r % 2) * 2 + 1)
        box = QGroupBox("Object tracking")
        bl = QVBoxLayout(box)
        bl.addLayout(grid)
        bl.addWidget(self.check_drift)
        bl.addWidget(self.check_show)
        b_track = QPushButton("Track objects and compute MSD")
        b_track.clicked.connect(self._run_tracking)
        bl.addWidget(b_track)

        tbox = QGroupBox("Flow tracers (no object tracking)")
        tl = QGridLayout(tbox)
        tl.addWidget(QLabel("Seed spacing (px)"), 0, 0)
        tl.addWidget(self.sp_spacing, 0, 1)
        tl.addWidget(QLabel("Reseed every (frames, 0=never)"), 0, 2)
        tl.addWidget(self.sp_reseed, 0, 3)
        b_tr = QPushButton("Compute flow-tracer MSD")
        b_tr.clicked.connect(self._run_tracers)
        tl.addWidget(b_tr, 1, 0, 1, 4)

        self.table = QTableWidget(0, 9)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.itemSelectionChanged.connect(self._on_selection)
        btns = QHBoxLayout()
        for text, fn in [("Join selected (2)", self._join), ("Delete selected", self._delete),
                         ("Export CSV", self._export)]:
            b = QPushButton(text)
            b.clicked.connect(fn)
            btns.addWidget(b)
        # Add-all button
        b_all = QPushButton("Add all")
        b_all.clicked.connect(self._add_all)
        btns.addWidget(b_all)

        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.fig = Figure(figsize=(5, 5))
        self.canvas = FigureCanvasQTAgg(self.fig)

        layout = QVBoxLayout(self)
        layout.addWidget(box)
        layout.addWidget(tbox)
        layout.addWidget(self.table, 1)
        layout.addLayout(btns)
        layout.addWidget(self.summary)
        layout.addWidget(self.canvas, 2)

        for w in (self.cb_source,):
            w.currentIndexChanged.connect(self._reanalyze)
        for w in (self.sp_fit, self.sp_maxlag):
            w.valueChanged.connect(self._reanalyze)
        self.check_drift.toggled.connect(self._reanalyze)
        self.check_show.toggled.connect(lambda _: self.changed.emit())
        self._set_headers()

    # ------------------------------------------------------------
    def _units(self):
        ed = self.ed
        tl = "s" if ed.dt_s else "frame"
        return ed.xy_unit, tl, (ed.dt_s or 1.0)

    def _set_headers(self):
        u, tl, _ = self._units()
        self.table.setHorizontalHeaderLabels(
            ["ID", "Pts", "Gaps", f"D ({u}²/{tl})", "α", f"σ ({u})", f"Area ({u}²)",
             f"Perim ({u})", "Type"])

    def _key(self):
        return "pos" if self.cb_source.currentIndex() == 0 else "ipos"

    def _progress(self, text, total):
        dlg = QProgressDialog(text, None, 0, total, self)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(300)
        return dlg

    def _run_tracking(self):
        ed = self.ed
        dlg = self._progress("Extracting objects...", ed.n_frames)
        dets = []
        for f in range(ed.n_frames):
            dets.append(extract_objects(ed.masks[f], self.sp_minarea.value(), self.sp_radius.value()))
            dlg.setValue(f)
        raw = link_objects(dets, self.sp_maxdisp.value(), self.sp_maxgap.value())
        self.tracks = [t for t in raw if len(t["frames"]) >= self.sp_minlen.value()]
        for t in self.tracks:
            self._next_id += 1
            t["id"] = self._next_id
        dlg.setValue(ed.n_frames)
        if not self.tracks:
            QMessageBox.information(self, "MoviTrack", "No tracks found; relax the linking parameters.")
        self._reanalyze()

    def _tracer_frames(self):
        ed = self.ed
        lo, hi = ed._vrange
        u8 = np.clip((ed.height_stack - lo) / ((hi - lo) or 1.0) * 255, 0, 255).astype(np.uint8)
        u8[~ed.masks] = 0
        return u8

    def _run_tracers(self):
        ed = self.ed
        dlg = self._progress("Computing optical flow...", max(1, ed.n_frames - 1))
        self.tracers = flow_tracers(
            self._tracer_frames(), ed.masks, self.sp_spacing.value(), self.sp_reseed.value(),
            progress=dlg.setValue)
        dlg.setValue(max(1, ed.n_frames - 1))
        for i, t in enumerate(self.tracers):
            t["id"] = i
        self._reanalyze()

    def _reanalyze(self, *_):
        ed = self.ed
        _, _, dt = self._units()
        kw = dict(px_x=ed.px_x, px_y=ed.px_y, dt=dt, fit_frac=self.sp_fit.value() / 100.0,
                  max_lag=self.sp_maxlag.value(), drift=self.check_drift.isChecked(),
                  n_frames=ed.n_frames)
        self.res_obj = analyze(self.tracks, self._key(), **kw) if self.tracks else None
        self.res_tr = analyze(self.tracers, "pos", **kw) if self.tracers else None
        self._set_headers()
        self._fill_table()
        self._plot()
        self.changed.emit()

    # ------------------------------------------------------------
    def _fill_table(self):
        ed = self.ed
        a_key, p_key = ("area", "perim") if self._key() == "pos" else ("iarea", "iperim")
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.tracks))
        for r, (t, res) in enumerate(zip(self.tracks, self.res_obj["tracks"] if self.res_obj else [])):
            span = t["frames"][-1] - t["frames"][0] + 1
            vals = [t["id"], len(t["frames"]), span - len(t["frames"]), f"{res['D']:.4g}",
                    f"{res['alpha']:.2f}", f"{res['sigma']:.2f}",
                    f"{np.nanmean(t[a_key]) * ed.px_x * ed.px_y:.1f}",
                    f"{np.nanmean(t[p_key]) * ed.px_mean:.1f}", motion_type(res["alpha"])]
            for c, v in enumerate(vals):
                self.table.setItem(r, c, QTableWidgetItem(str(v)))
        self.table.blockSignals(False)
        lines = []
        u, tl, _ = self._units()
        for name, res in (("Objects", self.res_obj), ("Flow tracers", self.res_tr)):
            if res:
                lines.append(f"{name}: D = {res['D']:.4g} {u}²/{tl}, α = {res['alpha']:.2f} "
                             f"({motion_type(res['alpha'])}), σ = {res['sigma']:.2f} {u}")
        self.summary.setText("\n".join(lines))

    def selected_ids(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return {self.tracks[r]["id"] for r in rows if r < len(self.tracks)}

    def _on_selection(self):
        self._plot()
        self.changed.emit()

    def _plot(self):
        ed = self.ed
        u, tl, _ = self._units()
        self.fig.clear()
        ax = self.fig.add_subplot(211)
        ax2 = self.fig.add_subplot(212)
        sel = self.selected_ids()
        drew = False
        if self.res_obj:
            tau = self.res_obj["tau"]
            for t, p in zip(self.tracks, self.res_obj["tracks"]):
                is_sel = t["id"] in sel
                ax.plot(tau, p["msd"], color=COLORS[t["id"] % len(COLORS)] if is_sel else "0.75",
                        lw=2 if is_sel else 0.6, zorder=3 if is_sel else 1)
            drew = True
        for res, color, name in ((self.res_obj, "#d62728", "Objects"), (self.res_tr, "#1f77b4", "Tracers")):
            if not res:
                continue
            tau = res["tau"]
            ax.plot(tau, res["ens"], color=color, lw=2, label=f"{name}: D={res['D']:.3g}, α={res['alpha']:.2f}")
            ax.fill_between(tau, res["ens"] - res["sem"], res["ens"] + res["sem"], color=color, alpha=0.2)
            n = res["nfit"]
            if np.isfinite(res["D"]):
                ax.plot(tau[:n], 4 * res["D"] * tau[:n] + 4 * res["sigma"] ** 2, "--", color=color, lw=1)
            drew = True
        if drew:
            try:
                ax.set_xscale("log")
                ax.set_yscale("log")
            except ValueError:
                pass
            ax.legend(fontsize=7)
        ax.set_xlabel(f"τ ({tl})", fontsize=8)
        ax.set_ylabel(f"MSD ({u}²)", fontsize=8)
        ax.tick_params(labelsize=7)

        chosen = [t for t in self.tracks if t["id"] in sel]
        if len(chosen) == 1:
            t = chosen[0]
            a_key, p_key = ("area", "perim") if self._key() == "pos" else ("iarea", "iperim")
            ax2.plot(t["frames"], t[a_key] * ed.px_x * ed.px_y, color="tab:green")
            ax2.set_ylabel(f"Area ({u}²)", color="tab:green", fontsize=8)
            ax3 = ax2.twinx()
            ax3.plot(t["frames"], t[p_key] * ed.px_mean, color="tab:purple")
            ax3.set_ylabel(f"Perimeter ({u})", color="tab:purple", fontsize=8)
            ax3.tick_params(labelsize=7)
            ax2.set_xlabel("Frame", fontsize=8)
            ax2.set_title(f"Track {t['id']}: area and perimeter", fontsize=8)
        else:
            ax2.text(0.5, 0.5, "Select one track to see its area and perimeter",
                     ha="center", va="center", transform=ax2.transAxes, fontsize=8)
            ax2.set_axis_off()
        ax2.tick_params(labelsize=7)
        self.fig.tight_layout()
        self.canvas.draw_idle()

    def draw_tracks(self, ax, frame):
        """Draw trajectories up to the displayed frame on the editor image."""
        if not self.check_show.isChecked() or not self.tracks:
            return
        key = self._key()
        sel = self.selected_ids()
        for t in self.tracks:
            keep = t["frames"] <= frame
            if not keep.any():
                continue
            p = t[key][keep]
            color = COLORS[t["id"] % len(COLORS)]
            ax.plot(p[:, 1], p[:, 0], "-", color=color, lw=2.5 if t["id"] in sel else 1, alpha=0.9)
            if t["frames"][keep][-1] == frame:
                ax.plot(p[-1, 1], p[-1, 0], "o", color=color, ms=5)
                ax.text(p[-1, 1] + 3, p[-1, 0], f"T{t['id']}", color=color, fontsize=8)

    # ------------------------------------------------------------
    def _join(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        if len(rows) != 2:
            QMessageBox.information(self, "MoviTrack", "Select exactly two tracks to join.")
            return
        a, b = self.tracks[rows[0]], self.tracks[rows[1]]
        merged = join_tracks(a, b)
        if merged is None:
            QMessageBox.information(self, "MoviTrack", "The tracks overlap in time and cannot be the same object.")
            return
        merged["id"] = min(a["id"], b["id"])
        self.tracks = [t for t in self.tracks if t is not a and t is not b] + [merged]
        self.tracks.sort(key=lambda t: t["id"])
        self._reanalyze()

    def _delete(self):
        ids = self.selected_ids()
        self.tracks = [t for t in self.tracks if t["id"] not in ids]
        self._reanalyze()
    def _add_all(self):
        """Select all rows in the table."""
        self.table.selectAll()
        self._on_selection()   # fuerza actualización de gráficos y señal changed

    def _export(self):
        if not (self.res_obj or self.res_tr):
            QMessageBox.information(self, "MoviTrack", "Nothing to export yet.")
            return
        path = save_dialog(
            self, "movitrack_profiles", "Save MSD results",
            self.ed.default_export_name("_msd.csv", "msd.csv"), "CSV Files (*.csv)")[0]
        if not path:
            return
        if not path.lower().endswith(".csv"):
            path += ".csv"
        ed = self.ed
        stem = os.path.splitext(path)[0]
        u, tl, _ = self._units()
        key = self._key()
        with open(stem + "_tracks.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "points", f"D_{u}2_per_{tl}", "alpha", f"sigma_{u}", "type"])
            for t, p in zip(self.tracks, self.res_obj["tracks"] if self.res_obj else []):
                w.writerow([t["id"], len(t["frames"]), p["D"], p["alpha"], p["sigma"], motion_type(p["alpha"])])
        with open(stem + "_trajectories.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "frame", "y_px", "x_px", f"y_{u}", f"x_{u}", f"area_{u}2", f"perimeter_{u}",
                        f"influence_area_{u}2", f"influence_perimeter_{u}", "centroid_source"])
            for t in self.tracks:
                for k, f in enumerate(t["frames"]):
                    y, x = t[key][k]
                    w.writerow([t["id"], f, y, x, y * ed.px_y, x * ed.px_x,
                                t["area"][k] * ed.px_x * ed.px_y, t["perim"][k] * ed.px_mean,
                                t["iarea"][k] * ed.px_x * ed.px_y, t["iperim"][k] * ed.px_mean,
                                self.cb_source.currentText()])
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["series", "lag_frames", f"tau_{tl}", f"msd_{u}2", f"sem_{u}2", "n_pairs"])
            for name, res in (("ensemble_objects", self.res_obj), ("ensemble_tracers", self.res_tr)):
                if res:
                    for i, lag in enumerate(res["lags"]):
                        w.writerow([name, lag, res["tau"][i], res["ens"][i], res["sem"][i], res["cnt"][i]])
            if self.res_obj:
                for t, p in zip(self.tracks, self.res_obj["tracks"]):
                    for i, lag in enumerate(self.res_obj["lags"]):
                        w.writerow([f"track_{t['id']}", lag, self.res_obj["tau"][i], p["msd"][i], "", p["cnt"][i]])
        self.summary.setText(self.summary.text() + f"\nSaved {os.path.basename(path)}, _tracks.csv, _trajectories.csv")
