"""Mask editor segmentation: parameters, histogram, segmenting frames, watershed, undo, applying the mask.

Part of MaskEditorDialog: methods split from gui/movitrack_mask_editor.py during the reorganization (code unchanged).
"""
import numpy as np
from scipy import ndimage as ndi
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from skimage.morphology import disk
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QGridLayout, QGroupBox, QHBoxLayout, QLabel, QMessageBox, QProgressDialog, QPushButton
from preparatrium.core.polymers.skeleton import draw_centerline_mask
from preparatrium.core.processing.segmentation import segment_frame, temporal_majority, temporal_watershed
from preparatrium.gui.movitrack.editor_constants import MAX_UNDO


class EditorSegmentationMixin:
    """Mask editor segmentation: parameters, histogram, segmenting frames, watershed, undo, applying the mask."""

    # ------------------------------------------------------------
    #                      Segmentation
    # ------------------------------------------------------------
    def _params(self):
        return dict(
            background=self.cb_bg.currentText(), bg_sigma=self.sp_bgsig.value(),
            sigma=self.sp_sigma.value(), dark=self.cb_pol.currentIndex() == 1,
            method=self.cb_method.currentText(), offset=self.sl_offset.value() / 10.0,
            k=self.sp_k.value(), manual=self.sl_manual.value() / 10.0, block=self.sp_block.value(),
            hyst=self.sp_hyst.value(), open=self.sp_open.value(), close=self.sp_close.value(),
            fill=self.sp_fill.value(), min_area=self.sp_minarea.value(),
            brightness=float(self.sl_bright.value()), contrast=self.sl_contrast.value() / 100.0,
            upper=self.sl_upper.value() / 10.0)

    def _update_param_states(self):
        m = self.cb_method.currentText()
        self.sl_manual.setEnabled(m == "Manual")
        self.sp_k.setEnabled(m == "Mean + k*std")
        self.sp_block.setEnabled(m == "Local (adaptive)")
        self.sp_hyst.setEnabled(m != "Local (adaptive)")
        self.sp_bgsig.setEnabled(self.cb_bg.currentText() == "Gaussian")

    def _on_param_changed(self, *_):
        self.lbl_offset.setText(f"{self.sl_offset.value() / 10.0:+.1f} %")
        self.lbl_manual.setText(f"{self.sl_manual.value() / 10.0:.1f} %")
        self.lbl_bright.setText(f"{self.sl_bright.value():+d} %")
        self.lbl_contrast.setText(f"x{self.sl_contrast.value() / 100.0:.2f}")
        up = self.sl_upper.value()
        self.lbl_upper.setText("off" if up >= 1000 else f"{up / 10.0:.1f} %")
        self._update_param_states()
        if self.check_live.isChecked():
            self._segment_current()
        else:
            self._redraw()
            self._update_hist()

    def _update_hist(self, info=None):
        if info is None:
            _, info = segment_frame(self.height_img, self._params())
        self.hist_fig.clear()
        ax = self.hist_fig.add_subplot(111)
        ax.hist(info["image"][::2, ::2].ravel(), bins=80, color="gray")
        ax.axvline(info["high"], color="red")
        if info["low"] is not None:
            ax.axvline(info["low"], color="orange", ls="--")
        if info.get("upper") is not None:
            ax.axvline(info["upper"], color="deepskyblue")
        ax.set_yticks([])
        ax.tick_params(labelsize=7)
        self.hist_fig.tight_layout(pad=0.3)
        self.hist_canvas.draw_idle()

    def _set_masks(self, sl, value):
        self.masks[sl] = value
        self._counts[sl] = -1

    def _segment_current(self):
        mask, info = segment_frame(self.height_img, self._params())
        if self.check_watershed.isChecked():
            previous = self.masks[self.frame - 1] if self.frame > 0 else None
            mask, stats = self._temporal_watershed(mask, previous)
            self.status_label.setText(
                f"Watershed: {stats['split_components']} components split; "
                f"{stats['fallback_components']} without history")
        self._set_masks(self.frame, mask)
        self.edited.discard(self.frame)
        self._redraw()
        self._update_hist(info)

    def _segment_all(self):
        p = self._params()
        if self.check_adapt.isChecked():
            # Reference = current frame: the red/blue lines shown in the histogram.
            info = segment_frame(self.height_img, p)[1]
            p["adapt_ref"] = {"offset_sd": info["offset_sd"], "upper_q": info["upper_q"]}
        self._undo.append((slice(None), self.masks.copy()))
        del self._undo[:-MAX_UNDO]
        keep = self.check_keep.isChecked()
        dlg = QProgressDialog("Segmenting frames...", None, 0, self.n_frames, self)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(300)
        new = self.masks.copy()
        todo = [f for f in range(self.n_frames) if not (keep and f in self.edited)]
        for i, f in enumerate(todo):
            new[f] = segment_frame(self.height_stack[f], p)[0]
            dlg.setValue(i)
        smoothed = temporal_majority(new, self.sp_twin.value())
        split_count = fallback_count = 0
        for f in todo:
            mask = smoothed[f]
            if self.check_watershed.isChecked():
                previous = self.masks[f - 1] if f > 0 else None
                mask, stats = self._temporal_watershed(mask, previous)
                split_count += stats["split_components"]
                fallback_count += stats["fallback_components"]
            self._set_masks(f, mask)
            self.edited.discard(f)
        dlg.setValue(self.n_frames)
        self._redraw()
        self._update_hist()
        message = f"Segmented {len(todo)} frames"
        if self.check_watershed.isChecked():
            message += f"; watershed: {split_count} split, {fallback_count} without history"
        self.status_label.setText(message)

    def _temporal_watershed(self, mask, previous):
        return temporal_watershed(mask, previous, motion_radius=self.sp_watershed_motion.value(),
                                  peak_distance=self.sp_watershed_peaks.value())

    def _apply_watershed(self):
        """Apply the temporal watershed to every frame in the current edit scope,
        pushing an undo entry first so 'Undo watershed' reverts exactly this."""
        if not self.check_watershed.isChecked():
            self.check_watershed.setChecked(True)
        frames = list(self._scope_frames())
        if not frames:
            return
        self._push_undo()
        split_count = fallback_count = 0
        for f in frames:
            previous = self.masks[f - 1] if f > 0 else None
            mask, stats = self._temporal_watershed(self.masks[f], previous)
            split_count += stats["split_components"]
            fallback_count += stats["fallback_components"]
            self._set_masks(f, mask)
            self.edited.discard(f)
        self._redraw()
        self._update_hist()
        self.status_label.setText(
            f"Watershed applied to {len(frames)} frame(s): {split_count} split, "
            f"{fallback_count} without history (Undo watershed to revert)")

    def _undo_watershed(self):
        if not self._undo:
            self.status_label.setText("Nothing to undo")
            return
        self._undo_mask()
        self.status_label.setText("Watershed edit undone")

    # ------------------------------------------------------------
    #                      Mask handling
    # ------------------------------------------------------------
    def _scope(self):
        i = self.cb_scope.currentIndex()
        if i == 0:
            return slice(self.frame, self.frame + 1)
        return slice(self.frame, None) if i == 1 else slice(None)

    def _scope_frames(self):
        return range(*self._scope().indices(self.n_frames))

    def _push_undo(self):
        sl = self._scope()
        self._undo.append((sl, self.masks[sl].copy()))
        del self._undo[:-MAX_UNDO]
        self.edited.update(self._scope_frames())

    def _undo_mask(self):
        if not self._undo:
            return
        sl, data = self._undo.pop()
        self._set_masks(sl, data)
        start = sl.start or 0
        if start != self.frame:
            self.slider.setValue(start)
        else:
            self._redraw()

    def _apply_mask(self):
        self.mask_applied.emit(self.masks.copy())
        self.accept()

    def _apply_selected_as_mask(self):
        rows = [self.items[r] for r in self._selected_rows() if self.items[r]["kind"] != "section"]
        if not rows:
            QMessageBox.information(self, "MoviTrack", "Select one or more polymers first.")
            return
        out = np.zeros_like(self.masks)
        for it in rows:
            m = draw_centerline_mask(self.shape, it["centerline"], width=0)
            for b in it.get("branches", []):
                m |= draw_centerline_mask(self.shape, b, width=0)
            width_px = np.nanmean(it["widths"]) / self.px_mean if np.any(np.isfinite(it["widths"])) else 4
            out[it["frame"]] |= ndi.binary_dilation(m, disk(max(1, int(round(width_px / 2)))))
        self.mask_applied.emit(out)
        self.accept()

    def _build_segmentation_box(self):
        seg = QGroupBox("Segmentation")
        g = QGridLayout(seg)
        rows = [
            ("Background", self.cb_bg), ("Background sigma (px)", self.sp_bgsig),
            ("Smoothing sigma (px)", self.sp_sigma), ("Objects", self.cb_pol),
            ("Brightness", self.sl_bright), ("Contrast", self.sl_contrast),
            ("Threshold method", self.cb_method), ("Offset", self.sl_offset),
            ("Manual level", self.sl_manual), ("Upper threshold", self.sl_upper),
            ("k (mean + k*std)", self.sp_k),
            ("Local block (px)", self.sp_block), ("Hysteresis low (%)", self.sp_hyst),
            ("Opening radius", self.sp_open), ("Closing radius", self.sp_close),
            ("Fill holes < (px)", self.sp_fill), ("Min object area (px)", self.sp_minarea),
        ]
        value_labels = {self.sl_offset: self.lbl_offset, self.sl_manual: self.lbl_manual,
                        self.sl_bright: self.lbl_bright, self.sl_contrast: self.lbl_contrast,
                        self.sl_upper: self.lbl_upper}
        for r, (text, w) in enumerate(rows):
            g.addWidget(QLabel(text), r, 0)
            g.addWidget(w, r, 1)
            if w in value_labels:
                g.addWidget(value_labels[w], r, 2)
        btn_reset_bc = QPushButton("Reset brightness / contrast / upper")
        btn_reset_bc.clicked.connect(self._reset_bc)
        g.addWidget(btn_reset_bc, len(rows), 0, 1, 3)
        for w in (self.cb_bg, self.cb_pol, self.cb_method):
            w.currentIndexChanged.connect(self._on_param_changed)
        for w in (self.sp_bgsig, self.sp_sigma, self.sp_k, self.sp_block, self.sp_hyst,
                  self.sp_open, self.sp_close, self.sp_fill, self.sp_minarea,
                  self.sl_offset, self.sl_manual, self.sl_bright, self.sl_contrast, self.sl_upper):
            w.valueChanged.connect(self._on_param_changed)

        self.hist_fig = Figure(figsize=(3.2, 1.5))
        self.hist_canvas = FigureCanvasQTAgg(self.hist_fig)
        self.hist_canvas.setFixedHeight(130)

        seg_btns = QHBoxLayout()
        b1 = QPushButton("Segment this frame")
        b2 = QPushButton("Segment all frames")
        b1.clicked.connect(self._segment_current)
        b2.clicked.connect(self._segment_all)
        seg_btns.addWidget(b1)
        seg_btns.addWidget(b2)
        return seg, seg_btns

    def _build_temporal_box(self):
        temporal = QGroupBox("All frames")
        tg = QGridLayout(temporal)
        tg.addWidget(QLabel("Temporal smoothing (frames)"), 0, 0)
        tg.addWidget(self.sp_twin, 0, 1)
        tg.addWidget(self.check_keep, 1, 0, 1, 2)
        tg.addWidget(self.check_adapt, 2, 0, 1, 2)
        tg.addWidget(self.check_live, 3, 0, 1, 2)
        tg.addWidget(self.check_watershed, 4, 0, 1, 2)
        tg.addWidget(QLabel("Max frame motion (px)"), 5, 0)
        tg.addWidget(self.sp_watershed_motion, 5, 1)
        tg.addWidget(QLabel("Fallback peak spacing (px)"), 6, 0)
        tg.addWidget(self.sp_watershed_peaks, 6, 1)
        tg.addWidget(self.btn_ws_apply, 7, 0)
        tg.addWidget(self.btn_ws_undo, 7, 1)
        return temporal
