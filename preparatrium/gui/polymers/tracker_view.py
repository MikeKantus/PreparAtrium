"""Polymer tracker display: frame overlay rendering and the result plots.

Part of PolymerTrackerDialog: methods split from gui/polymer_tracker_dialog.py during the reorganization (code unchanged).
"""
import numpy as np
import cv2
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from scipy.ndimage import label as nd_label
from preparatrium.core.polymers.object_tracking import get_component_by_label
from preparatrium.gui.polymers.plot_colors import plt_colors


class TrackerViewMixin:
    """Polymer tracker display: frame overlay rendering and the result plots."""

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
                comp = get_component_by_label(self.masks[f], label_val)
                if comp is not None:
                    # Draw selected mask with semi-transparent blue
                    mask_pts = np.where(comp)
                    overlay_merge[mask_pts[0], mask_pts[1]] = (255, 0, 0)  # Blue in BGR
            alpha = 0.3
            rgb = cv2.addWeighted(rgb, 1 - alpha, overlay_merge, alpha, 0)
        
        if self.result is not None:
            pos = self.result["seg_pos"]
            status = self.result.get("seg_status")
            ok = np.isfinite(pos[:, f]).all(axis=1)
            if ok.any():
                # Interpolated points are red; direct detections remain yellow.
                for k in range(len(pos)):
                    if ok[k]:
                        y, x = int(round(pos[k, f, 0])), int(round(pos[k, f, 1]))
                        color = (
                            (255, 60, 60)
                            if status is not None and status[k, f] == "interpolated"
                            else (0, 255, 255)
                        )
                        cv2.circle(rgb, (x, y), 3, color, -1)
                        # Put segment number nearby
                        cv2.putText(rgb, str(k), (x + 8, y - 8),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                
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
