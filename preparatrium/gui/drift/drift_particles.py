"""Drift panel particle tracking: picking points on the canvas and aligning on them.

Part of DriftWindow: methods split from gui/drift_panel.py during the reorganization (code unchanged).
"""
import numpy as np
from PySide6.QtGui import QPixmap
from preparatrium.core.drift.pipeline import DriftPipeline


class ParticlePickingMixin:
    """Drift panel particle tracking: picking points on the canvas and aligning on them."""

    def _canvas_image_coords(self, pos):
        if self.current_stack is None:
            return None
        pix = self.label_current.pixmap()
        if pix is None or pix.width() == 0 or pix.height() == 0:
            return None
        H, W = self.current_stack.shape[1], self.current_stack.shape[2]
        ox = (self.label_current.width() - pix.width()) / 2.0
        oy = (self.label_current.height() - pix.height()) / 2.0
        x = (pos.x() - ox) * W / pix.width()
        y = (pos.y() - oy) * H / pix.height()
        if 0 <= x < W and 0 <= y < H:
            return float(y), float(x)
        return None

    def _on_canvas_click(self, y, x):
        if self.current_stack is None:
            return
        if self._pending_point is None:
            self._pending_point = (y, x)
            self.status_label.setText(
                f"Point at ({x:.0f}, {y:.0f}); click again to set its influence area (radius)")
        else:
            r = float(np.hypot(y - self._pending_point[0], x - self._pending_point[1]))
            if r < 3:
                r = float(self.spin_point_radius.value())
            self.particle_points.append(self._pending_point)
            self.particle_radii.append(r)
            self._pending_point = None
            self.status_label.setText(
                f"Point {len(self.particle_points)} added (radius {r:.0f} px). "
                "Click to add another point, then run Fine particle tracking alignment.")
        self._draw_point_markers()

    def clear_particle_points(self):
        self.particle_points = []
        self.particle_radii = []
        self._pending_point = None
        self.status_label.setText("Tracking points cleared")
        self._draw_point_markers()

    def _draw_point_markers(self):
        if self.current_stack is None:
            return
        pix = self.label_current.pixmap()
        if pix is None or pix.width() == 0:
            return
        img = pix.toImage()
        if img.width() == 0:
            return
        from PySide6.QtCore import QPointF
        from PySide6.QtGui import QPainter, QPen, QColor
        H, W = self.current_stack.shape[1], self.current_stack.shape[2]
        sx = img.width() / W
        sy = img.height() / H
        p = QPainter(img)
        p.setPen(QPen(QColor("yellow"), 2))
        for (py, px), r in zip(self.particle_points, self.particle_radii):
            p.drawEllipse(QPointF(px * sx, py * sy), r * sx, r * sy)
            p.drawPoint(QPointF(px * sx, py * sy))
        if self._pending_point is not None:
            py, px = self._pending_point
            p.setPen(QPen(QColor("cyan"), 2))
            p.drawPoint(QPointF(px * sx, py * sy))
        p.end()
        self.label_current.setPixmap(QPixmap.fromImage(img))

    def align_particle_tracking(self):
        if self.current_stack is None:
            self.status_label.setText("Load a video first")
            return
        if not self.particle_points:
            self.status_label.setText("Click on the current video to choose tracking points first")
            return

        self.status_label.setText("Fine particle tracking alignment...")
        self.progress.setValue(0)

        frames = self.current_stack
        tm_frames = getattr(self, "tm_frames", None)
        if (self.processed_stack is not None and tm_frames is not None
                and np.shape(self.processed_stack) == np.shape(tm_frames)):
            frames = self.processed_stack

        pipeline = DriftPipeline(frames)
        aligned, masks, drifts, conf = pipeline.run_particle_tracking(
            frames, self.particle_points, self.particle_radii,
            search_radius=self.spin_pt_search.value(), min_score=self.spin_pt_minscore.value())

        self.particle_drifts = drifts
        self.particle_confidence = conf
        self._set_processed_stack(aligned, masks, drifts)
        n_ok = int((conf > 0).sum())
        self.status_label.setText(
            f"Particle tracking alignment completed "
            f"({n_ok}/{len(frames)} frames with valid point tracks)")
        self.progress.setValue(100)
