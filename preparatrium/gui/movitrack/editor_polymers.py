"""Mask editor polymers and profiles: detection parameters, detection, measuring, cut / join / delete.

Part of MaskEditorDialog: methods split from gui/movitrack_mask_editor.py during the reorganization (code unchanged).
"""
import numpy as np
from PySide6.QtWidgets import QCheckBox, QComboBox, QGridLayout, QGroupBox, QLabel, QMessageBox, QSpinBox
from preparatrium.core.polymers.skeleton import cut_mask_along_centerline, detect_polymers_from_skeleton, join_mask_endpoints
from preparatrium.core.movitrack.particle_vectors import SkeletonDetectionParams
from preparatrium.core.polymers.measurements import measure_item
from preparatrium.gui.movitrack.editor_constants import SCOPES


class EditorPolymersMixin:
    """Mask editor polymers and profiles: detection parameters, detection, measuring, cut / join / delete."""

    # ------------------------------------------------------------
    #                      Polymer handling
    # ------------------------------------------------------------
    def skeleton_detection_params(self):
        return SkeletonDetectionParams(self.sp_minlen.value(), self.sp_minw.value(),
                                       self.check_branch.isChecked())

    def set_skeleton_detection_params(self, params):
        self.sp_minlen.setValue(params.min_length_px)
        self.sp_minw.setValue(params.min_width_px)
        self.check_branch.setChecked(params.allow_branching)

    def _detect(self):
        """Detect polymers in the mask of the displayed frame; replaces earlier auto results there."""
        params = self.skeleton_detection_params()
        found = detect_polymers_from_skeleton(
            self.mask, min_length_px=params.min_length_px, min_width_px=params.min_width_px,
            allow_branching=params.allow_branching)
        self.items = [it for it in self.items
                      if not (it["kind"] == "auto" and it["frame"] == self.frame)]
        for d in found:
            it = self._new_polymer(d["centerline"], "auto")
            it["branches"] = [np.asarray(b, dtype=float) for b in d.get("branches", [])]
            self.items.append(it)
        self._refresh_table()
        self._redraw()
        self.status_label.setText(f"{len(found)} polymers detected in frame {self.frame}")

    def _new_item(self, kind, **fields):
        self._uid += 1
        it = {"kind": kind, "frame": self.frame, "uid": self._uid, **fields}
        self._measure(it)
        return it

    def _new_polymer(self, centerline, kind):
        return self._new_item(kind, centerline=np.asarray(centerline, dtype=float))

    def _measure(self, it):
        measure_item(it, self.height_stack[it["frame"]], self.px_x, self.px_y, self.px_mean, self.sp_maxw.value())

    def _remeasure_all(self):
        for it in self.items:
            self._measure(it)
        self._refresh_table()

    def _selected_rows(self):
        return sorted({i.row() for i in self.table.selectedIndexes()})

    def _cut_selected(self):
        rows = [r for r in self._selected_rows() if self.items[r]["kind"] != "section"]
        if not rows:
            QMessageBox.information(self, "MoviTrack", "Select one or more polymers to cut.")
            return
        self._push_undo()
        for f in self._scope_frames():
            m = self.masks[f]
            for r in rows:
                m = cut_mask_along_centerline(m, self.items[r]["centerline"], width=2)
            self._set_masks(f, m)
        self._redraw()
        self.status_label.setText("Mask cut along selected centerlines")

    def _join_selected(self):
        rows = [r for r in self._selected_rows() if self.items[r]["kind"] != "section"]
        if len(rows) != 2:
            QMessageBox.information(self, "MoviTrack", "Select exactly two polymers to join.")
            return
        self._push_undo()
        c1, c2 = self.items[rows[0]]["centerline"], self.items[rows[1]]["centerline"]
        for f in self._scope_frames():
            self._set_masks(f, join_mask_endpoints(self.masks[f], c1, c2))
        self._redraw()
        self.status_label.setText("Polymers joined on mask")

    def _delete_selected(self):
        for r in reversed(self._selected_rows()):
            del self.items[r]
        self._refresh_table()
        self._redraw()

    def _build_params_box(self):
        # Polymer detection / profile parameters and edit scope
        defaults = SkeletonDetectionParams()
        self.sp_minlen = self._spin(QSpinBox, 1, 5000, defaults.min_length_px)
        self.sp_minw = self._spin(QSpinBox, 1, 200, defaults.min_width_px)
        self.sp_maxw = self._spin(QSpinBox, 5, 400, 40)
        self.sp_brush = self._spin(QSpinBox, 1, 100, 5)
        self.cb_scope = QComboBox()
        self.cb_scope.addItems(SCOPES)
        params = QGroupBox("Detection and editing")
        pg = QGridLayout(params)
        r = 0
        pg.addWidget(QLabel("Units"), r, 0)
        pg.addWidget(self.cb_units, r, 1)
        
        for r, (text, w) in enumerate([
            ("Min length (skeleton px)", self.sp_minlen), ("Min width (px)", self.sp_minw),
            ("Max profile width (px)", self.sp_maxw), ("Brush radius (px)", self.sp_brush),
            ("Edits apply to", self.cb_scope),
        ]):
            pg.addWidget(QLabel(text), r, 0)
            pg.addWidget(w, r, 1)
        self.check_branch = QCheckBox("Allow branching")
        self.check_branch.setChecked(defaults.allow_branching)
        self.check_branch.setToolTip("Detect side branches at least as long as 'Min length' and count them (Br column).\nOff: only the longest path is kept.")
        pg.addWidget(self.check_branch, pg.rowCount(), 0, 1, 2)
        self.mode = "navigate"
        return params
