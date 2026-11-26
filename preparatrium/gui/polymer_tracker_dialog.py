# gui/polymer_tracker_dialog.py
"""Dialog to select one polymer on a frame (click) and track it and its longitudinal
segments through the whole stack: per-segment vector map, motion decomposition
(translation / rotation / deformation) and MSD. Core logic lives in core/polymer_track.
"""
import numpy as np
import cv2
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QPushButton,
    QSlider, QSpinBox, QVBoxLayout, QWidget, QGroupBox,
)

from preparatrium.core.polymers.segment_motion import (
    analyze_selected_polymer,
    segment_displacements,
    split_centerline,
)
from preparatrium.core.polymers.object_tracking import select_component, centerline_of
from preparatrium.core.session import get_session_name, default_filename
from preparatrium.gui.widgets.file_dialogs import save_dialog
from preparatrium.gui.styles.app_theme import section_title
from scipy.ndimage import label as nd_label


def _get_component_by_label(mask, label_value):
    """Extract a single connected component from a boolean mask by its label."""
    if not mask.any():
        return None
    labeled, num_features = nd_label(mask)
    if label_value < 1 or label_value > num_features:
        return None
    return labeled == label_value


def _pixel_size_nm(meta, shape):
    meta = meta or {}
    H, W = shape
    base = meta.get("pixel_size_nm") or meta.get("pixel_size") or meta.get("pixel_size_x")
    px_x = float(base) if base else None
    px_y = float(base) if base else None
    if meta.get("x_range_nm") and meta.get("x_pixels"):
        px_x = float(meta["x_range_nm"]) / float(meta["x_pixels"])
    if meta.get("y_range_nm") and meta.get("y_pixels"):
        px_y = float(meta["y_range_nm"]) / float(meta["y_pixels"])
    if px_x is None and meta.get("x_range_nm"):
        px_x = float(meta["x_range_nm"]) / W
    if px_y is None and meta.get("y_range_nm"):
        px_y = float(meta["y_range_nm"]) / H
    if px_x is None or px_y is None:
        return None
    return px_x, px_y


class _ClickLabel(QLabel):
    clicked = Signal(int, int, int)  # y, x, button (1=left, 2=right)

    def __init__(self, pixmap_size_getter, parent=None):
        super().__init__(parent)
        self._pixmap_size_getter = pixmap_size_getter
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(200, 200)

    def mousePressEvent(self, ev):
        pix = self.pixmap()
        if pix is None:
            return
        pw, ph = pix.width(), pix.height()
        ox = (self.width() - pw) / 2.0
        oy = (self.height() - ph) / 2.0
        x = (ev.position().x() - ox) * self._pixmap_size_getter()[1] / pw
        y = (ev.position().y() - oy) * self._pixmap_size_getter()[0] / ph
        if 0 <= x < self._pixmap_size_getter()[1] and 0 <= y < self._pixmap_size_getter()[0]:
            button = 1 if ev.button() == Qt.LeftButton else 2 if ev.button() == Qt.RightButton else 0
            self.clicked.emit(int(round(y)), int(round(x)), button)


class _CandidatePickerDialog(QDialog):
    """Modal prompt shown when tracking is uncertain: the frame is displayed with the
    candidate positions as numbered red circles (yellow cross = last known position);
    the user clicks the candidate that is the tracked polymer, or skips the frame."""

    def __init__(self, frame_u8, mask, candidates, last_pos=None, title="", parent=None):
        super().__init__(parent)
        self.setWindowTitle(title or "Confirm tracked polymer")
        self.choice = None
        self.candidates = list(candidates)
        self._frame_u8 = frame_u8
        self._mask = mask
        self._last_pos = last_pos
        self._frame_shape = frame_u8.shape
        H, W = frame_u8.shape
        rgb = cv2.cvtColor(np.ascontiguousarray(frame_u8), cv2.COLOR_GRAY2RGB)
        if mask is not None and mask.any():
            rgb[mask] = (rgb[mask].astype(np.float32) * 0.35 + np.array([0, 220, 0]) * 0.65).astype(np.uint8)
        for i, c in enumerate(self.candidates):
            y, x = int(round(c["pos"][0])), int(round(c["pos"][1]))
        self.label = _ClickLabel(lambda: (H, W))
        self.label.clicked.connect(self._on_click)
        btn_skip = QPushButton("Skip (treat as missing)")
        btn_skip.clicked.connect(self._on_skip)
        btn_cancel = QPushButton("Cancel (abort tracking)")
        btn_cancel.clicked.connect(self.reject)
        
        # Store original candidates for right-click addition
        self._original_candidates = list(candidates)
        
        # Initial render
        self._update_image()
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Click the numbered candidate that is the tracked polymer. "
                             "Yellow cross = last position. Right-click to add a new candidate."))
        lay.addWidget(self.label)
        lay.addWidget(btn_skip)
        lay.addWidget(btn_cancel)

    def _on_click(self, y, x, button):
        if button == 2:  # Right-click
            # Add a new candidate at the clicked position
            new_candidate = {"pos": np.array([float(y), float(x)])}
            self.candidates.append(new_candidate)
            self.choice = len(self.candidates) - 1
            self._update_image()
            return
        
        if not self.candidates:
            return
        dists = [float(np.hypot(c["pos"][0] - y, c["pos"][1] - x)) for c in self.candidates]
        j = int(np.argmin(dists))
        if dists[j] <= 25:
            self.choice = j
            self.accept()

    def _on_skip(self):
        self.choice = None
        self.accept()
    
    def _update_image(self):
        """Regenerate the image with current candidates."""
        H, W = self._frame_shape
        rgb = cv2.cvtColor(np.ascontiguousarray(self._frame_u8), cv2.COLOR_GRAY2RGB)
        if self._mask is not None and self._mask.any():
            rgb[self._mask] = (rgb[self._mask].astype(np.float32) * 0.35 + np.array([0, 220, 0]) * 0.65).astype(np.uint8)
        for i, c in enumerate(self.candidates):
            y, x = int(round(c["pos"][0])), int(round(c["pos"][1]))
            cv2.circle(rgb, (x, y), 8, (255, 80, 80), 2)
            cv2.putText(rgb, str(i), (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        if self._last_pos is not None and np.isfinite(self._last_pos).all():
            ly, lx = int(round(self._last_pos[0])), int(round(self._last_pos[1]))
            cv2.drawMarker(rgb, (lx, ly), (0, 255, 255), cv2.MARKER_CROSS, 12, 2)
        qimg = QImage(rgb.data, W, H, 3 * W, QImage.Format_RGB888).copy()
        self.label.setPixmap(QPixmap.fromImage(qimg))


class PolymerTrackerDialog(QDialog):
    def __init__(self, stack_u8, raw_stack, masks, meta=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("PreparAtrium - Track selected polymer")
        self.resize(1350, 780)

        self.stack = np.asarray(stack_u8)
        self.raw = np.asarray(raw_stack, dtype=np.float32)
        self.masks = np.asarray(masks, dtype=bool)
        self.meta = dict(meta) if meta else {}
        self.T, self.H, self.W = self.stack.shape
        self.seed_frame = 0
        self.seed_mask = None
        self.seed_centerline = None
        self.seed_splits = None
        self.result = None
        self.merge_mode = False
        self.selected_masks = []  # For merge mode - store selected mask indices

        calib = _pixel_size_nm(self.meta, (self.H, self.W))
        self.px_x, self.px_y = calib if calib else (1.0, 1.0)
        fps = self.meta.get("real_fps") or self.meta.get("fps") or self.meta.get("frame_rate_fps") or 10
        self.dt = 1.0 / float(fps)

        self.img_label = _ClickLabel(lambda: (self.H, self.W))
        self.img_label.clicked.connect(self._on_image_click)
        self.frame_slider = QSlider(Qt.Horizontal)
        self.frame_slider.setRange(0, self.T - 1)
        self.frame_slider.valueChanged.connect(self._render)
        self.frame_label = QLabel("Frame 0")

        self.seed_label = QLabel("Seed: none (click on a polymer)")
        self.spin_seed_frame = QSpinBox()
        self.spin_seed_frame.setRange(0, self.T - 1)
        self.spin_seed_frame.setValue(0)
        self.spin_segments = QSpinBox()
        self.spin_segments.setRange(1, 50)
        self.spin_segments.setValue(6)
        self.spin_width = QSpinBox()
        self.spin_width.setRange(1, 10)
        self.spin_width.setValue(2)
        self.spin_maxdisp = QDoubleSpinBox()
        self.spin_maxdisp.setRange(1.0, 200.0)
        self.spin_maxdisp.setValue(15.0)
        self.spin_maxgap = QSpinBox()
        self.spin_maxgap.setRange(0, 100)
        self.spin_maxgap.setValue(5)
        self.spin_search = QSpinBox()
        self.spin_search.setRange(5, 300)
        self.spin_search.setValue(30)
        self.spin_minscore = QDoubleSpinBox()
        self.spin_minscore.setRange(0.0, 1.0)
        self.spin_minscore.setSingleStep(0.05)
        self.spin_minscore.setValue(0.4)
        self.spin_maxlag = QSpinBox()
        self.spin_maxlag.setRange(2, max(2, self.T - 1))
        self.spin_maxlag.setValue(min(30, self.T - 1))
        
        # Tracking uncertainty parameters
        self.chk_ask = QCheckBox("Ask when uncertain")
        self.chk_ask.setChecked(False)
        self.spin_uncert = QDoubleSpinBox()
        self.spin_uncert.setRange(0.05, 1.0)
        self.spin_uncert.setSingleStep(0.05)
        self.spin_uncert.setValue(0.7)
        self.spin_band = QDoubleSpinBox()
        self.spin_band.setRange(0.0, 0.5)
        self.spin_band.setSingleStep(0.05)
        self.spin_band.setValue(0.15)
        
        form = QFormLayout()
        form.addRow("Seed frame:", self.spin_seed_frame)
        form.addRow("Segments:", self.spin_segments)
        form.addRow("Segment width (px):", self.spin_width)
        form.addRow("Max displacement (px):", self.spin_maxdisp)
        form.addRow("Max gap (frames):", self.spin_maxgap)
        form.addRow("Search radius (px):", self.spin_search)
        form.addRow("Min match score:", self.spin_minscore)
        form.addRow("Max MSD lag:", self.spin_maxlag)
        form.addRow("Ask when uncertain:", self.chk_ask)
        form.addRow("Uncertainty cost:", self.spin_uncert)
        form.addRow("Score band:", self.spin_band)

        self.btn_run = QPushButton("Run tracking")
        self.btn_run.clicked.connect(self.run)
        self.btn_export = QPushButton("Export CSVs...")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self.export_csvs)
        self.status = QLabel("Click on a polymer in the image to select it.")
        
        # Merge mode controls
        self.chk_merge_mode = QCheckBox("Merge mode (select multiple masks with left-click, right-click to merge)")
        self.chk_merge_mode.setChecked(False)
        self.chk_merge_mode.stateChanged.connect(self._on_merge_mode_changed)
        self.btn_edit_masks = QPushButton("Edit masks...")
        self.btn_edit_masks.clicked.connect(self._edit_masks)
        
        self.fig = Figure(figsize=(6, 6), dpi=110)
        self.canvas = FigureCanvas(self.fig)
        self.ax_map = self.fig.add_subplot(121)
        self.ax_msd = self.fig.add_subplot(122)

        left = QVBoxLayout()
        left.addWidget(section_title("Frame (click to select polymer)"))
        left.addWidget(self.img_label, 1)
        row = QHBoxLayout()
        row.addWidget(self.frame_slider, 1)
        row.addWidget(self.frame_label)
        row_widget = QWidget()
        row_widget.setLayout(row)
        left.addWidget(row_widget)

        right = QVBoxLayout()
        right.addWidget(section_title("Selected polymer tracking"))
        right.addWidget(self.seed_label)
        right.addLayout(form)
        right.addWidget(self.chk_merge_mode)
        right.addWidget(self.btn_edit_masks)
        right.addWidget(self.btn_run)
        right.addWidget(self.btn_export)
        right.addWidget(self.canvas, 1)
        right.addWidget(self.status)

        main = QHBoxLayout(self)
        main.addLayout(left, 1)
        main.addLayout(right, 1)
        self._render()

    # ------------------------------------------------------------
    def _confirm_fn(self, frame, kind, candidates, last_pos=None, segment=None):
        """User-in-the-loop disambiguation (TrackMate-style): show the frame with the
        candidate positions and let the user click the one being tracked."""
        title = (f"Frame {frame}: confirm tracked polymer" if kind == "object"
                 else f"Frame {frame}, segment {segment}: confirm segment position")
        dlg = _CandidatePickerDialog(self.stack[frame], self.masks[frame], candidates,
                                     last_pos=last_pos, title=title, parent=self)
        dlg.exec()
        if dlg.choice is not None:
            self.status.setText(f"Frame {frame}: user picked candidate {dlg.choice}")
        return dlg.choice
    
    def _on_merge_mode_changed(self, state):
        """Toggle merge mode."""
        self.merge_mode = state == 2  # 2 = Qt.Checked
        if self.merge_mode:
            self.selected_masks = []
            self.status.setText("Merge mode: Select masks with left-click, right-click to merge.")
        else:
            self.selected_masks = []
            self.status.setText("Click on a polymer in the image to select it.")
        self._render()
    
    def _edit_masks(self):
        """Open mask editor for the current frame."""
        f = self.frame_slider.value()
        from preparatrium.gui.movitrack_mask_editor import MaskEditorDialog
        calib = _pixel_size_nm(self.meta, (self.H, self.W))
        fps = self.meta.get("real_fps") or self.meta.get("fps") or self.meta.get("frame_rate_fps") or 10
        
        dlg = MaskEditorDialog(
            np.expand_dims(self.raw[f], axis=0),
            px_x_nm=calib[0] if calib else None, px_y_nm=calib[1] if calib else None,
            z_amp_nm=None, mask=self.masks[f:f+1], dt_s=1.0 / float(fps) if fps else None,
            parent=self, source_filename=self.meta.get("source_filename")
        )
        
        def apply_mask(new_masks):
            # Update the mask for the current frame
            if new_masks is not None and len(new_masks) > 0:
                self.masks[f] = new_masks[0]
                self._render()
                self.status.setText("Mask updated. Re-click to select polymer.")
        
        dlg.mask_applied.connect(apply_mask)
        dlg.exec()

    def _on_image_click(self, y, x, button=1):
        f = self.frame_slider.value()
        
        if self.merge_mode:
            # Merge mode: select multiple masks
            if button == 1:  # Left-click to select/deselect
                try:
                    comp, label_val = select_component(self.masks[f], point=(y, x))
                    # Find the label index in selected_masks
                    if label_val in self.selected_masks:
                        self.selected_masks.remove(label_val)
                        self.status.setText(f"Deselected mask {label_val}. {len(self.selected_masks)} masks selected.")
                    else:
                        self.selected_masks.append(label_val)
                        self.status.setText(f"Selected mask {label_val}. {len(self.selected_masks)} masks selected.")
                except ValueError:
                    self.status.setText("Click landed outside any mask; try again.")
            elif button == 2 and len(self.selected_masks) > 1:  # Right-click to merge
                # Merge all selected masks into one
                merged = np.zeros((self.H, self.W), dtype=bool)
                num_merged = len(self.selected_masks)
                for label_val in self.selected_masks:
                    comp = _get_component_by_label(self.masks[f], label_val)
                    if comp is not None:
                        merged = merged | comp
                # Clear the frame and add the merged mask
                self.masks[f] = merged
                self.selected_masks = []
                self.merge_mode = False
                self.chk_merge_mode.setChecked(False)
                self.status.setText(f"Merged {num_merged} masks into one. Re-click to select.")
            self._render()
            return
        
        # Normal mode: select single mask
        try:
            comp, label_val = select_component(self.masks[f], point=(y, x))
        except ValueError:
            self.status.setText("Click landed outside any mask; try again.")
            return
        # Find the label value for display
        labeled, _ = nd_label(self.masks[f])
        mask_label = labeled[y, x] if comp[y, x] else 0
        self.seed_mask = comp
        self.seed_frame = f
        self.spin_seed_frame.setValue(f)
        
        # Calculate centerline and preview segments automatically
        centerline = centerline_of(comp)
        if centerline is not None and len(centerline) >= 4:
            n_segments = self.spin_segments.value()
            splits = split_centerline(centerline, n_segments=n_segments)
            self.seed_centerline = centerline
            self.seed_splits = splits
            self.seed_label.setText(f"Seed: frame {f}, area {int(comp.sum())} px, centerline length {len(centerline)} px")
            self.status.setText("Seed set with centerline and segments. Adjust parameters and press Run tracking.")
        else:
            self.seed_centerline = None
            self.seed_splits = None
            self.seed_label.setText(f"Seed: frame {f}, component area {int(comp.sum())} px (no valid centerline)")
            self.status.setText("Seed set but no valid centerline found. Try a different mask.")
        self._render()

    def _render(self):
        f = int(self.frame_slider.value())
        self.frame_label.setText(f"Frame {f} / {self.T - 1}")
        g = np.ascontiguousarray(self.stack[f])
        rgb = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
        m = self.masks[f]
        if m.any():
            rgb[m] = (rgb[m].astype(np.float32) * 0.35 + np.array([0, 220, 0]) * 0.65).astype(np.uint8)
        if self.seed_mask is not None and f == self.seed_frame:
            rgb[self.seed_mask] = (255, 60, 60)
            # Draw centerline and segment splits with 50% transparency
            if self.seed_centerline is not None:
                overlay = np.zeros((self.H, self.W, 3), dtype=np.uint8)
                # Draw centerline in white
                for i in range(len(self.seed_centerline) - 1):
                    y1, x1 = int(round(self.seed_centerline[i, 0])), int(round(self.seed_centerline[i, 1]))
                    y2, x2 = int(round(self.seed_centerline[i + 1, 0])), int(round(self.seed_centerline[i + 1, 1]))
                    cv2.line(overlay, (x1, y1), (x2, y2), (255, 255, 255), 2)
                # Draw segment split points as yellow circles
                if self.seed_splits is not None:
                    for sp in self.seed_splits:
                        y, x = int(round(sp[0])), int(round(sp[1]))
                        cv2.circle(overlay, (x, y), 4, (0, 255, 255), -1)
                # Blend with 50% transparency
                alpha = 0.5
                rgb = cv2.addWeighted(rgb, 1 - alpha, overlay, alpha, 0)
        # Show mask numbers on all masks in the current frame
        if m.any():
            labeled, num_features = nd_label(m)
            for lbl in range(1, num_features + 1):
                comp = labeled == lbl
                # Get centroid of the mask
                y_coords, x_coords = np.where(comp)
                if len(y_coords) > 0 and len(x_coords) > 0:
                    y_centroid = int(np.mean(y_coords))
                    x_centroid = int(np.mean(x_coords))
                    # Draw the label number
                    cv2.putText(rgb, str(lbl), (x_centroid + 5, y_centroid - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # Show selected masks in merge mode
        if self.merge_mode and self.selected_masks:
            overlay_merge = np.zeros((self.H, self.W, 3), dtype=np.uint8)
            for label_val in self.selected_masks:
                comp = _get_component_by_label(self.masks[f], label_val)
                if comp is not None:
                    # Draw selected mask with semi-transparent blue
                    mask_pts = np.where(comp)
                    overlay_merge[mask_pts[0], mask_pts[1]] = (255, 0, 0)  # Blue in BGR
            alpha = 0.3
            rgb = cv2.addWeighted(rgb, 1 - alpha, overlay_merge, alpha, 0)
        
        if self.result is not None:
            pos = self.result["seg_pos"]
            ok = np.isfinite(pos[:, f]).all(axis=1)
            if ok.any():
                # Draw segment endpoints as yellow dots with numbers
                for k in range(len(pos)):
                    if ok[k]:
                        y, x = int(round(pos[k, f, 0])), int(round(pos[k, f, 1]))
                        cv2.circle(rgb, (x, y), 3, (0, 255, 255), -1)  # Yellow dot
                        # Put segment number nearby
                        cv2.putText(rgb, str(k), (x + 8, y - 8),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                
                # Draw segment profiles as semi-transparent lines (50% transparency)
                overlay = np.zeros((self.H, self.W, 3), dtype=np.uint8)
                for k in range(len(pos) - 1):
                    if ok[k] and ok[k + 1]:
                        y1, x1 = int(round(pos[k, f, 0])), int(round(pos[k, f, 1]))
                        y2, x2 = int(round(pos[k + 1, f, 0])), int(round(pos[k + 1, f, 1]))
                        cv2.line(overlay, (x1, y1), (x2, y2), (0, 255, 255), 2)
                # Blend overlay with 50% transparency
                alpha = 0.5
                rgb = cv2.addWeighted(rgb, 1 - alpha, overlay, alpha, 0)
        qimg = QImage(rgb.data, self.W, self.H, 3 * self.W, QImage.Format_RGB888).copy()
        self.img_label.setPixmap(QPixmap.fromImage(qimg).scaled(
            self.img_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def run(self):
        if self.seed_mask is None:
            self.status.setText("Select a polymer first (click on it).")
            return
        self.seed_frame = int(self.spin_seed_frame.value())
        if self.seed_mask.shape != (self.H, self.W):
            self.status.setText("Seed frame changed: re-click the polymer on the new frame.")
            return
        # Disable interactive confirmation by default for faster tracking
        confirm_fn = self._confirm_fn if self.chk_ask.isChecked() else None
        try:
            self.result = analyze_selected_polymer(
                self.raw, self.masks, self.seed_mask, seed_frame=self.seed_frame,
                n_segments=self.spin_segments.value(), width=self.spin_width.value(),
                max_disp=self.spin_maxdisp.value(), max_gap=self.spin_maxgap.value(),
                search_radius=self.spin_search.value(), min_score=self.spin_minscore.value(),
                max_lag=self.spin_maxlag.value(), px_x=self.px_x, px_y=self.px_y, dt=self.dt,
                confirm_fn=confirm_fn, uncertainty_cost=self.spin_uncert.value(),
                uncertain_band=self.spin_band.value())
        except Exception as exc:
            self.status.setText(f"Tracking failed: {exc}")
            return
        self._plot()
        self._render()
        self.btn_export.setEnabled(True)
        obj = self.result["object"]
        n = int(obj["present"].sum())
        gaps = obj["gaps"]
        dec = self.result["decomposition"]
        tr = dec["trans"]
        tr_ok = np.isfinite(tr).all(axis=1)
        mean_speed = np.nanmean(np.hypot(tr[tr_ok, 0] * self.px_y, tr[tr_ok, 1] * self.px_x)) if tr_ok.any() else np.nan
        mw = self.result["msd_whole"]
        self.status.setText(
            f"Tracked {n}/{self.T} frames, gaps {gaps}. "
            f"Mean step {mean_speed:.2f} nm/frame, MSD D={mw['D']:.3g}, alpha={mw['alpha']:.2f}.")

    def _plot(self):
        res = self.result
        self.ax_map.clear()
        self.ax_msd.clear()
        pano = np.mean(self.raw, axis=0)
        self.ax_map.imshow(pano, cmap="gray")
        cl = res["centerline"]
        self.ax_map.plot(cl[:, 1], cl[:, 0], "c-", lw=1, alpha=0.8)
        pos, disp = res["seg_pos"], res["seg_disp"]
        K = pos.shape[0]
        cmap = plt_colors(K)
        for k in range(K):
            ok = np.isfinite(pos[k]).all(axis=1) & np.isfinite(np.roll(pos[k], -1, axis=0)).all(axis=1)
            ok[-1] = False
            if not ok.any():
                continue
            f_idx = np.flatnonzero(ok)
            x = pos[k, f_idx, 1]
            y = pos[k, f_idx, 0]
            dx = disp[k, f_idx, 1] * self.px_x
            dy = disp[k, f_idx, 0] * self.px_y
            self.ax_map.quiver(x, y, dx, dy, color=cmap[k], angles="xy", scale_units="xy",
                               scale=1, width=0.004)
        self.ax_map.set_title("Per-segment displacement vectors", fontsize=10)
        sm = res["msd_segments"]
        tau = sm["tau"]
        for k in range(K):
            self.ax_msd.loglog(tau, sm["msd"][k], color=cmap[k], lw=1, label=f"seg {k}")
        mw = res["msd_whole"]
        self.ax_msd.loglog(mw["lags"] * self.dt, mw["msd"], "k--", lw=2, label="whole polymer")
        self.ax_msd.set_xlabel(f"lag (s, dt={self.dt:.3g})", fontsize=9)
        self.ax_msd.set_ylabel("MSD", fontsize=9)
        self.ax_msd.set_title("MSD per segment vs whole polymer", fontsize=10)
        self.ax_msd.legend(fontsize=7, loc='center left', bbox_to_anchor=(1, 0.5))
        self.fig.tight_layout(rect=[0, 0, 0.9, 1])
        self.canvas.draw()

    # ------------------------------------------------------------
    def _default_base(self):
        name = get_session_name() or self.meta.get("source_filename") or "polymer_track"
        base = default_filename("", "").rstrip("_") if False else name
        import os
        return os.path.splitext(str(base))[0]

    def export_csvs(self):
        if self.result is None:
            return
        base = save_dialog(self, "polymer_track_csv", "Save tracking CSVs (base name)",
                           self._default_base(), "CSV base (*.csv)")[0]
        if not base:
            return
        if base.lower().endswith(".csv"):
            base = base[:-4]
        res = self.result
        pos, disp, scores = res["seg_pos"], res["seg_disp"], res["seg_scores"]
        K, T, _ = pos.shape
        rows = []
        for k in range(K):
            for f in range(T - 1):
                rows.append((f, k, pos[k, f, 0], pos[k, f, 1],
                             disp[k, f, 0] if np.isfinite(disp[k, f]).all() else np.nan,
                             disp[k, f, 1] if np.isfinite(disp[k, f]).all() else np.nan,
                             scores[k, f + 1]))
        np.savetxt(base + "_segment_tracks.csv", np.asarray(rows), delimiter=",", comments="",
                   fmt="%.6f",
                   header="frame,segment,y_px,x_px,dy_px,dx_px,match_score")
        dec = res["decomposition"]
        drows = [(f, dec["trans"][f, 0], dec["trans"][f, 1], dec["rot_deg"][f],
                  dec["scale"][f], dec["resid_rms"][f], dec["n_seg"][f])
                 for f in range(T - 1)]
        np.savetxt(base + "_motion_decomposition.csv", np.asarray(drows), delimiter=",",
                   comments="", fmt="%.6f",
                   header="step,trans_y_px,trans_x_px,rot_deg,scale,resid_rms_px,n_segments")
        sm, mw = res["msd_segments"], res["msd_whole"]
        msd_mat = np.column_stack([sm["tau"], mw["msd"][: len(sm["tau"])], sm["msd"].T])
        np.savetxt(base + "_msd.csv", msd_mat, delimiter=",", comments="", fmt="%.6f",
                   header="tau_s,msd_whole," + ",".join(f"msd_seg{k}" for k in range(K)))
        self.status.setText(f"CSVs saved: {base}_segment_tracks.csv, "
                            f"{base}_motion_decomposition.csv, {base}_msd.csv")


def plt_colors(K):
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap("tab10" if K <= 10 else "hsv")
    return [cmap(k % 10 if K <= 10 else k / max(1, K - 1)) for k in range(K)]
