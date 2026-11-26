"""Kymograph manager slope lists: detected / saved slopes, scrolling, export, boxplot.

Part of KymoManager: methods split from gui/kymo_manager.py during the reorganization (code unchanged).
"""
import os
import csv
from datetime import datetime


import logging

logger = logging.getLogger(__name__)


class KymoSlopeListsMixin:
    """Kymograph manager slope lists: detected / saved slopes, scrolling, export, boxplot."""

    def _rebuild_slope_list(self):
        self.lines = []
        for index, (start, end) in enumerate(self.detected_segments):
            fit = self.controller.compute_fit_for_segment(self.detected_ys, self.detected_values, start, end)
            if fit is not None:
                self.lines.append({"index": index, "segment": (start, end), "slope": fit[0]})
        self.next_line_id = len(self.lines)
        self._draw_slope_lists()

    def _set_slope_list_offset(self, value):
        self.slope_list_offset = int(value)
        self._draw_slope_lists()

    def _set_saved_list_offset(self, value):
        self.saved_list_offset = int(value)
        self._draw_slope_lists()

    @staticmethod
    def _configure_scrollbar(slider, maximum, value):
        maximum = max(0, maximum)
        slider.valmax = maximum
        slider.ax.set_ylim(0, max(1, maximum))
        slider.eventson = False
        slider.set_val(min(value, maximum))
        slider.eventson = True

    def _draw_slope_lists(self):
        self.ax_list.clear()
        self.ax_list.set_axis_off()
        self.ax_list.set_title("Slopes")
        self.ax_pinned.clear()
        self.ax_pinned.set_axis_off()
        self.ax_pinned.set_title("Saved")
        available_lines = [line for line in self.lines if line['index'] not in self.accepted_segments]
        saved_lines = [line for line in self.lines if line['index'] in self.accepted_segments]
        visible_rows = 9
        self._configure_scrollbar(self.slider_list_scroll, len(available_lines) - visible_rows, self.slope_list_offset)
        self._configure_scrollbar(self.slider_pinned_scroll, len(saved_lines) - visible_rows, self.saved_list_offset)
        slope_start = self.slope_list_offset
        saved_start = self.saved_list_offset

        for row, line in enumerate(available_lines[slope_start:slope_start + visible_rows]):
            y = 0.94 - row * 0.10
            self.ax_list.text(0.02, y, '✓', color='green', transform=self.ax_list.transAxes, va='center', fontsize=12)
            self.ax_list.text(0.20, y, f"{line['slope']:.3g} nm/s", transform=self.ax_list.transAxes, va='center', fontsize=8)
            self.ax_list.text(0.88, y, '✗', color='red', transform=self.ax_list.transAxes, va='center', fontsize=12)
        for row, line in enumerate(saved_lines[saved_start:saved_start + visible_rows]):
            y = 0.94 - row * 0.10
            self.ax_pinned.text(0.05, y, f"{line['slope']:.3g} nm/s", transform=self.ax_pinned.transAxes, va='center', fontsize=8)
        self.fig.canvas.draw_idle()

    def reset_analysis(self, event=None):
        self.controller.apply_smoothing()
        self.fig.canvas.draw_idle()

    def export_lines(self, event):
        base = os.path.dirname(self.controller.path) if self.controller.path else "."

        # Export normal slopes
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(base, f"kymo_slopes_{timestamp}.csv")

        logger.info(f"Exporting slopes to: {out_path}")
        self.ax_controls.text(0.5, 0.02, "Saved successfully", ha='center', color='green', fontsize=10)
        self.fig.canvas.draw_idle()

        with open(out_path, "w", newline="") as f:
            w = csv.writer(f, delimiter='\t')
            w.writerow(["id", "type", "phase", "slope", "intercept", "r",
                        "t0", "t1", "x0", "x1", "kymo"])
            for e in self.lines:
                w.writerow([
                    e["id"], e["tipo"], e["phase"], e["slope"], e["intercept"], e["r"],
                    e["t0"], e["t1"], e["x0"], e["x1"], e["kymo"]
                ])
        # Export saved slopes
        if self.pinned_values:
            out_path2 = os.path.join(base, f"saved_slopes_{timestamp}.csv")
            logger.info(f"Exporting saved slopes to: {out_path2}")
            self.ax_controls.text(0.5, 0.02, "Saved successfully", ha='center', color='green', fontsize=10)
            self.fig.canvas.draw_idle()

            with open(out_path2, "w", newline="") as f:
                w = csv.writer(f, delimiter=';')
                w.writerow(["id", "type", "phase", "slope", "intercept", "r",
                            "t0", "t1", "x0", "x1", "kymo"])
                for e in self.pinned_values:
                    w.writerow([
                        e["id"], e["tipo"], e["phase"], e["slope"], e["intercept"], e["r"],
                        e["t0"], e["t1"], e["x0"], e["x1"], e["kymo"]
                    ])

    def update_boxplot(self):
        self.ax_boxplot.clear()
        self.ax_boxplot.set_title("Slope distribution", fontsize=10)

        if len(self.pinned_values) > 0:
            slopes = [e["slope"] for e in self.pinned_values]
            self.ax_boxplot.boxplot(slopes, vert=False)
        else:
            self.ax_boxplot.text(0.5, 0.5, "No data", ha='center', va='center')

        self.ax_boxplot.set_yticks([])
        self.ax_boxplot.figure.canvas.draw_idle()
