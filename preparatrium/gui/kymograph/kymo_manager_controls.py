"""Kymograph manager (matplotlib window) controls: sliders, ROI selector, manual fit / pick modes.

Part of KymoManager: methods split from gui/kymo_manager.py during the reorganization (code unchanged).
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider, RectangleSelector, RadioButtons

from preparatrium.gui.utils.help_descriptions import get_help_text

import logging

logger = logging.getLogger(__name__)


class KymoControlsMixin:
    """Kymograph manager (matplotlib window) controls: sliders, ROI selector, manual fit / pick modes."""

    # -------------------------
    # CONTROL PANEL
    # -------------------------
    def build_controls(self):
        def control_axes(bounds):
            return self.ax_controls.inset_axes(bounds)

        xL = 0.05
        w = 0.90
        xR = 0.53
        y = 0.87
        dy = 0.06

        # Navigation buttons between kymos
        ax_prev_kymo = plt.axes([0.35, 0.95, 0.10, 0.04])
        self.button_prev_kymo = Button(ax_prev_kymo, '← Previous')
        self.button_prev_kymo.on_clicked(self.prev_kymo)

        # Help button between Previous and Next
        ax_help_nav = plt.axes([0.50, 0.95, 0.04, 0.04])
        self.button_help_nav = Button(ax_help_nav, '?')
        self.button_help_nav.on_clicked(lambda e: self._show_help("kymo_navigation"))

        ax_next_kymo = plt.axes([0.65, 0.95, 0.10, 0.04])
        self.button_next_kymo = Button(ax_next_kymo, 'Next →')
        self.button_next_kymo.on_clicked(self.next_kymo)

        # Smoothing (left column)
        ax_smooth = control_axes([xL, y, w, 0.07])
        self.radio_smooth = RadioButtons(ax_smooth, ('Gaussian', 'Median', 'None'))
        self.radio_smooth.on_clicked(self.controller.set_smoothing_mode)

        y = 0.78
        ax_sigma = control_axes([xL, y, w, 0.045])
        self.slider_sigma = Slider(ax_sigma, 'Filter', 1, 9, valinit=3, valstep=1)
        self.slider_sigma.on_changed(self.controller.set_smoothing_param)

        ax_prev = control_axes([0.05, 0.18, 0.42, 0.05])
        self.button_preview = Button(ax_prev, 'Preview')
        self.button_preview.on_clicked(lambda e: self.controller.preview_smoothing())

        ax_apply = control_axes([0.53, 0.18, 0.42, 0.05])
        self.button_apply = Button(ax_apply, 'Apply')
        self.button_apply.on_clicked(lambda e: self.controller.apply_smoothing())

        # Right column (brightness/contrast, time, Z)
        y = 0.70

        ax_bright = control_axes([xL, y, w, 0.045])
        self.slider_bright = Slider(ax_bright, 'Brightness', -0.5, 0.5, valinit=0.0)
        self.slider_bright.on_changed(self.update_brightness)

        y = 0.62
        ax_contrast = control_axes([xL, y, w, 0.045])
        self.slider_contrast = Slider(ax_contrast, 'Contrast', 0.1, 3.0, valinit=1.0)
        self.slider_contrast.on_changed(self.update_contrast)

        y = 0.46
        ax_zthr = control_axes([xL, y, w, 0.045])
        self.slider_zthr = Slider(ax_zthr, 'Z thr', 0.0, 1.0, valinit=0.2)
        self.slider_zthr.on_changed(self.update_z_threshold)

        # Second left column: sensitivity + ROI + profiles
        y = 0.54
        ax_sens = control_axes([xL, y, w, 0.045])
        self.slider_sens = Slider(ax_sens, 'Sensitivity', 0.0, 1.0, valinit=0.5)
        self.slider_sens.on_changed(self.update_sensitivity)

        y = 0.38
        ax_roi = control_axes([0.05, y, 0.42, 0.05])
        self.button_roi = Button(ax_roi, 'ROI')
        self.button_roi.on_clicked(self.toggle_roi_mode)
        
        ax_roi_reset = control_axes([0.53, y, 0.42, 0.05])
        self.button_roi_reset = Button(ax_roi_reset, 'Reset ROI')
        self.button_roi_reset.on_clicked(self.reset_roi)

        # Second right column: detection, fit, picking, reset, export
        y = 0.32
        ax_detect = control_axes([0.05, y, 0.42, 0.05])
        self.button_detect = Button(ax_detect, 'Detect')
        self.button_detect.on_clicked(self.run_detection)

        ax_manualfit = control_axes([0.53, y, 0.42, 0.05])
        self.button_manualfit = Button(ax_manualfit, 'Manual fit')
        self.button_manualfit.on_clicked(self.toggle_manual_fit)

        y = 0.26
        ax_pick = control_axes([0.05, y, 0.42, 0.05])
        self.button_pick = Button(ax_pick, 'Manual picking')
        self.button_pick.on_clicked(self.toggle_manual_pick)
        
        # Help button below Manual picking
        ax_help_pick = control_axes([0.05, y - 0.06, 0.42, 0.04])
        self.button_help_pick = Button(ax_help_pick, '?')
        self.button_help_pick.on_clicked(lambda e: self._show_help("manual_picking"))

        ax_reset = control_axes([0.53, y, 0.42, 0.05])
        self.button_reset = Button(ax_reset, 'RESET')
        self.button_reset.on_clicked(self.reset_analysis)
        
        # Help button below RESET
        ax_help_reset = control_axes([0.53, y - 0.06, 0.42, 0.04])
        self.button_help_reset = Button(ax_help_reset, '?')
        self.button_help_reset.on_clicked(lambda e: self._show_help("kymo_reset"))

        y = 0.1
        ax_export = control_axes([0.05, y, 0.90, 0.05])
        self.button_export = Button(ax_export, 'Export')
        self.button_export.on_clicked(self.export_lines)

    # -------------------------
    # UPDATES
    # -------------------------
    def update_brightness(self, val):
        self.controller.brightness = float(val)
        self.controller.apply_smoothing()

    def update_contrast(self, val):
        self.controller.contrast = float(val)
        self.controller.apply_smoothing()

    def update_time_scale_text(self, text):
        try:
            self.controller.time_per_frame = float(text)
            self.refresh_plots()
        except:
            logger.warning("Invalid value.")

    def update_z_scale(self, text):
        self.controller.set_z_max(text)

    def update_sensitivity(self, val):
        self.controller.edge_sensitivity = float(val)

    def update_z_threshold(self, val):
        self.controller.z_threshold = float(val)

    # -------------------------
    # ROI
    # -------------------------
    def toggle_roi_mode(self, event=None):
        if self.roi_active:
            self.disable_roi_selector()
        else:
            self.enable_roi_selector()

    def enable_roi_selector(self):
        self._deactivate_modes(except_mode='roi')
        self.roi_active = True

        if self.roi_selector is not None:
            self.roi_selector.set_active(True)
            return

        def onselect(eclick, erelease):
            x0, y0 = eclick.xdata, erelease.ydata
            x1, y1 = erelease.xdata, erelease.ydata
            if None in (x0, y0, x1, y1):
                return
            image = self.controller.kymo_smooth
            if image is None:
                return
            height, width = image.shape
            px0 = int(np.clip(x0 / self.controller.pixel_size, 0, width - 1))
            px1 = int(np.clip(x1 / self.controller.pixel_size, 0, width - 1))
            py0 = int(np.clip(y0 / self.controller.time_per_frame, 0, height - 1))
            py1 = int(np.clip(y1 / self.controller.time_per_frame, 0, height - 1))
            self.controller.apply_roi(px0, px1, py0, py1)
            self.analyzer.draw_roi(x0, x1, y0, y1)
            self.fig.canvas.draw_idle()

        self.roi_selector = RectangleSelector(
            self.ax_img, onselect, useblit=True,
            button=[1], minspanx=5, minspany=5,
            interactive=True
        )

    def disable_roi_selector(self):
        self.roi_active = False
        if self.roi_selector is not None:
            self.roi_selector.set_active(False)

    def reset_roi(self, event=None):
        self.controller.reset_roi()
        self.fig.canvas.draw_idle()

    def toggle_manual_fit(self, event=None):
        self.manual_fit_mode = not self.manual_fit_mode
        if self.manual_fit_mode:
            self._deactivate_modes(except_mode='manual_fit')

    def toggle_manual_pick(self, event=None):
        self.manual_pick_mode = not self.manual_pick_mode
        if self.manual_pick_mode:
            self._deactivate_modes(except_mode='manual_pick')
        self.pick_start = None
        self.pick_end = None
        self.button_pick.label.set_text('Cancel picking' if self.manual_pick_mode else 'Manual picking')
        self.fig.canvas.draw_idle()

    def _deactivate_modes(self, except_mode=None):
        if except_mode != 'roi':
            self.disable_roi_selector()
        if except_mode != 'manual_fit':
            self.manual_fit_mode = False
        if except_mode != 'manual_pick':
            self.manual_pick_mode = False
            self.pick_start = None
            self.pick_end = None
            if hasattr(self, 'button_pick'):
                self.button_pick.label.set_text('Manual picking')
