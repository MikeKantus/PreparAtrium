# gui/polymer_tracker_dialog.py
"""Dialog to select one polymer on a frame (click) and track it and its longitudinal
segments through the whole stack: per-segment vector map, motion decomposition
(translation / rotation / deformation) and MSD. Core logic lives in core/polymer_track.
"""
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from preparatrium.core.polymers.segment_motion import analyze_selected_polymer, split_centerline
from preparatrium.core.polymers.object_tracking import select_component, centerline_of
from preparatrium.core.session import get_session_name, default_filename
from preparatrium.gui.widgets.file_dialogs import save_dialog
from preparatrium.gui.styles.app_theme import section_title
from scipy.ndimage import label as nd_label
from preparatrium.core.movitrack.frames import pixel_size_nm
from preparatrium.core.processing.segmentation import temporal_watershed
from preparatrium.core.polymers.object_tracking import get_component_by_label
from preparatrium.core.polymers.segment_motion import mean_translation_step
from preparatrium.core.movitrack.export import write_polymer_track_csvs
from preparatrium.gui.polymers.candidate_picker import _ClickLabel, _CandidatePickerDialog
from preparatrium.gui.polymers.tracker_view import TrackerViewMixin


class PolymerTrackerDialog(TrackerViewMixin, QDialog):
    def __init__(self, stack_u8, raw_stack, masks, meta=None, parent=None,
                 n_segments=None, preserve_seed_separation=False):
        super().__init__(parent)
        self.setWindowTitle("PreparAtrium - Track selected polymer")
        self.resize(1350, 780)

        self.stack = np.asarray(stack_u8)
        self.raw = np.asarray(raw_stack, dtype=np.float32)
        self.masks = np.asarray(masks, dtype=bool).copy()
        self.meta = dict(meta) if meta else {}
        self.T, self.H, self.W = self.stack.shape
        self.seed_frame = 0
        self.seed_mask = None
        self.seed_centerline = None
        self.seed_splits = None
        self.result = None
        self.merge_mode = False
        self.selected_masks = []  # For merge mode - store selected mask indices
        self.preserve_seed_separation = preserve_seed_separation

        calib = pixel_size_nm(self.meta, (self.H, self.W))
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
        self.spin_segments.setValue(int(n_segments) if n_segments is not None else 6)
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
        self.btn_edit_masks = QPushButton("Paint / erase first-frame mask...")
        self.btn_edit_masks.setToolTip(
            "Edit the first frame, then propagate its separate objects through later frames.")
        self.btn_edit_masks.clicked.connect(self._edit_masks)
        self.btn_separate_masks = QPushButton("Reapply first-frame separation")
        self.btn_separate_masks.clicked.connect(self._propagate_seed_separation)
        self.btn_separate_masks.setToolTip(
            "Keep objects that are separate in frame 0 separate if their masks later touch.")
        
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
        right.addWidget(self.btn_separate_masks)
        right.addWidget(self.btn_run)
        right.addWidget(self.btn_export)
        right.addWidget(self.canvas, 1)
        right.addWidget(self.status)

        main = QHBoxLayout(self)
        main.addLayout(left, 1)
        main.addLayout(right, 1)
        if self.preserve_seed_separation:
            self._propagate_seed_separation(show_status=False)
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
        """Paint or erase the first frame and use its identities for all later frames."""
        f = 0
        from preparatrium.gui.movitrack.mask_editor import MaskEditorDialog
        calib = pixel_size_nm(self.meta, (self.H, self.W))
        fps = self.meta.get("real_fps") or self.meta.get("fps") or self.meta.get("frame_rate_fps") or 10
        
        dlg = MaskEditorDialog(
            np.expand_dims(self.raw[f], axis=0),
            px_x_nm=calib[0] if calib else None, px_y_nm=calib[1] if calib else None,
            z_amp_nm=None, mask=self.masks[f:f+1], dt_s=1.0 / float(fps) if fps else None,
            parent=self, source_filename=self.meta.get("source_filename") or
            ((self.meta.get("source_files") or [None])[0])
        )
        
        def apply_mask(new_masks):
            # Update the mask for the current frame
            if new_masks is not None and len(new_masks) > 0:
                self.masks[f] = new_masks[0]
                self.seed_mask = None
                self.seed_centerline = None
                self.seed_splits = None
                self._propagate_seed_separation(show_status=False)
                self.frame_slider.setValue(0)
                self._render()
                self.status.setText(
                    "First-frame mask updated and its separations propagated. "
                    "Re-click to select a polymer.")
        
        dlg.mask_applied.connect(apply_mask)
        dlg.exec()

    def _propagate_seed_separation(self, show_status=True):
        """Split later touching masks according to the identities in the first frame."""
        masks = self.masks
        if len(masks) < 2 or not masks[0].any():
            if show_status:
                self.status.setText("Frame 0 must contain a mask before separation can be propagated.")
            return
        split_count = 0
        previous = masks[0].copy()
        motion_radius = max(1, int(round(self.spin_maxdisp.value())))
        for f in range(1, len(masks)):
            separated, info = temporal_watershed(
                masks[f], previous, motion_radius=motion_radius,
                peak_distance=max(2, motion_radius))
            masks[f] = separated
            previous = separated
            split_count += info["split_components"]
        self.seed_mask = None
        self.seed_centerline = None
        self.seed_splits = None
        self.result = None
        self.btn_export.setEnabled(False)
        self._render()
        if show_status:
            self.status.setText(
                f"First-frame identities propagated through all frames "
                f"({split_count} joined component(s) split). Re-select the polymer.")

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
                    comp = get_component_by_label(self.masks[f], label_val)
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
        mean_speed = mean_translation_step(self.result, self.px_x, self.px_y)
        mw = self.result["msd_whole"]
        interpolated = int(np.count_nonzero(self.result["seg_status"] == "interpolated"))
        self.status.setText(
            f"Tracked {n}/{self.T} frames, gaps {gaps}. "
            f"{interpolated} point(s) interpolated (red). "
            f"Mean step {mean_speed:.2f} nm/frame, MSD D={mw['D']:.3g}, alpha={mw['alpha']:.2f}.")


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
        write_polymer_track_csvs(base, self.result)
        self.status.setText(f"CSVs saved: {base}_segment_tracks.csv, "
                            f"{base}_motion_decomposition.csv, {base}_msd.csv")


