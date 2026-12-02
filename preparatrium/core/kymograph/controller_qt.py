"""Qt-based kymograph controller that doesn't depend on matplotlib analyzer."""
import numpy as np
from scipy.ndimage import gaussian_filter, median_filter
from preparatrium.core.kymograph.edges import detect_polymer_edges, select_segment_with_templates
from preparatrium.core.kymograph.rates import (
    detect_slope_segments, compute_fit_for_segment, compute_disassembly_rate, classify_phase,
)
from preparatrium.core.kymograph.smoothing import brightness_contrast

import logging

logger = logging.getLogger(__name__)


class KymoControllerQt:
    """Qt-based kymograph controller without matplotlib dependencies."""
    
    def __init__(self):
        # Smoothing
        self.smooth_mode = "Gaussian"
        self.sigma = 3
        self.median_size = 3

        # Calibration
        self.pixel_size = None
        self.time_per_frame = 1.0
        self.z_max = 1.0

        # Brightness/contrast
        self.brightness = 0.0
        self.contrast = 1.0
          
        # Edge detection sensitivity
        self.edge_sensitivity = 0.5   # 0 = permissive, 1 = strict

        # Z threshold (0-1, on normalized image)
        self.z_threshold = 0.0

        # Data
        self.kymo_raw = None
        self.kymo_smooth = None
        self.kymo_roi = None
        self.roi_bounds = None
        self.path = None

        # Smoothing cache
        self._last_smooth_params = None

        # Template profiles
        self.profiles = []
    
    # -------------------------
    # LOADING
    # -------------------------
    def load_kymo_array(self, kymo, pixel_size=1.0, time_per_frame=1.0):
        """Load a kymograph array directly."""
        self.pixel_size = pixel_size
        self.time_per_frame = time_per_frame
        self.kymo_raw = np.asarray(kymo, dtype=float)
        self.kymo_smooth = self.kymo_raw.copy()
        self.kymo_roi = self.kymo_smooth.copy()
        self.roi_bounds = None
    
    def reset_roi(self):
        """Reset ROI to full image."""
        self.roi_bounds = None
        if self.kymo_raw is not None:
            self.kymo_roi = self.kymo_smooth.copy()
    
    def apply_roi(self, x0, x1, y0, y1):
        """Apply ROI to the kymograph."""
        if self.kymo_smooth is None:
            return
        self.roi_bounds = (x0, x1, y0, y1)
        self.kymo_roi = self.kymo_smooth[y0:y1, x0:x1].copy()
    
    # -------------------------
    # SMOOTHING
    # -------------------------
    def set_smoothing_mode(self, mode):
        """Set smoothing mode."""
        if mode in ("Gaussian", "Median", "None"):
            self.smooth_mode = mode
    
    def set_smoothing_param(self, value):
        """Set smoothing parameter."""
        self.sigma = value
        self.median_size = value
    
    def apply_smoothing(self):
        """Apply smoothing to the kymograph."""
        if self.kymo_raw is None:
            return
        
        img = np.asarray(self.kymo_raw, dtype=float)
        
        if self.smooth_mode == "Gaussian" and self.sigma > 0:
            img = gaussian_filter(img, sigma=self.sigma)
        elif self.smooth_mode == "Median" and self.median_size > 0:
            img = median_filter(img, size=self.median_size)
        
        self.kymo_smooth = img
        self.reset_roi()
        return img
    
    def preview_smoothing(self):
        """Preview smoothing without applying."""
        return self.apply_smoothing()
    
    # -------------------------
    # BRIGHTNESS/CONTRAST
    # -------------------------
    def apply_brightness_contrast(self, img):
        """Apply brightness and contrast to an image."""
        if img is None:
            return None
        return brightness_contrast(img, self.brightness, self.contrast)
    
    # -------------------------
    # EDGE DETECTION
    # -------------------------
    def detect_polymer_edges(self):
        """Detect polymer edges in the ROI."""
        if self.kymo_roi is None:
            return None, None, None, None
        
        img = self.apply_brightness_contrast(self.kymo_roi)
        if img is None:
            return None, None, None, None
        
        # Normalize for edge detection
        img_norm = (img - np.nanmin(img)) / (np.nanmax(img) - np.nanmin(img) + 1e-10)
        img_norm = np.clip(img_norm, 0, 1)
        
        try:
            ys, xl, xr, values = detect_polymer_edges(
                img_norm, 
                sensitivity=self.edge_sensitivity,
                z_threshold=self.z_threshold
            )
            # Convert values to nm
            if ys is not None and values is not None:
                values = values * (self.pixel_size or 1.0)
            return ys, xl, xr, values
        except Exception as e:
            logger.warning("Edge detection failed: %s", e)
            return None, None, None, None
    
    def detect_slope_segments(self, ys, values):
        """Detect slope segments from edge data."""
        if ys is None or values is None:
            return []
        return list(detect_slope_segments(ys, values))
    
    def compute_fit_for_segment(self, ys, values, start, end):
        """Compute fit for a segment."""
        if ys is None or values is None:
            return None
        return compute_fit_for_segment(ys, values, start, end)
    
    def compute_fit_for_segment(self, ys, values, start, end):
        """Compute linear fit for a segment of the profile."""
        try:
            from preparatrium.core.kymograph.rates import compute_fit_for_segment
            return compute_fit_for_segment(ys, values, start, end)
        except Exception as e:
            logger.warning("Fit computation failed: %s", e)
            return None
    
    def manual_pick_profile(self, p0, p1):
        """Manually pick a profile line."""
        # Convert points to pixel coordinates
        x0, y0 = p0
        x1, y1 = p1
        
        # Convert from physical to pixel coordinates
        px0 = int(x0 / (self.pixel_size or 1.0))
        px1 = int(x1 / (self.pixel_size or 1.0))
        py0 = int(y0 / (self.time_per_frame or 1.0))
        py1 = int(y1 / (self.time_per_frame or 1.0))
        
        # Calculate the line
        num_points = max(abs(px1 - px0), abs(py1 - py0)) + 1
        x_coords = np.linspace(px0, px1, num_points).astype(int)
        y_coords = np.linspace(py0, py1, num_points).astype(int)
        
        # Get values along the line
        if self.kymo_roi is not None:
            values = self.kymo_roi[y_coords, x_coords] * (self.pixel_size or 1.0)
            return y_coords, x_coords
        return [], []
