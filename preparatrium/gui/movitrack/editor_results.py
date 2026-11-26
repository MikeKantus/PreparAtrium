"""Mask editor results: measured / saved tables, profile and timeline plots, CSV export, units.

Part of MaskEditorDialog: methods split from gui/movitrack_mask_editor.py during the reorganization (code unchanged).
"""
import os
import numpy as np
from scipy import ndimage as ndi
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QLabel, QMessageBox, QPushButton, QScrollArea, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget
from preparatrium.gui.movitrack.msd_panel import MsdPanel
from preparatrium.core.session import default_filename, name_from_path
from preparatrium.gui.widgets.file_dialogs import save_dialog
from preparatrium.core.movitrack.export import write_profile_csvs
from preparatrium.gui.movitrack.editor_constants import COLORS


class EditorResultsMixin:
    """Mask editor results: measured / saved tables, profile and timeline plots, CSV export, units."""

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

            # Button ALWAYS in the last column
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

        # Remove from the upper table the items that are already saved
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

        try:
            write_profile_csvs(path, points_path, self.saved, self.xy_unit, self.z_unit)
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

    def _build_results(self):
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
        return tabs
