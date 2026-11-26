# gui/kymo_model.py
# Scientific model for handling kymograph data, including centerline extraction, polymer detection, and kymograph generation.
import numpy as np
import json


from preparatrium.core.kymograph.extract import extract_kymograph
from preparatrium.core.kymograph.polymer_detection import detect_polymers




class KymoModel:
    """
    Scientific model for the kymogram panel.
    Contains no GUI. Only data, metadata, and scientific operations.
    """

    def __init__(self, stack, meta):
        """
        Parameters
        ----------
        stack : np.ndarray
            Final ECC video (frames, height, width)
        meta : dict
            Extended metadata (pixel_size_nm, real_fps, drift, ecc_transforms…)
        """
        self.stack = np.asarray(stack)
        self.meta = dict(meta) if meta is not None else {}
        # Base name of the video (if present in the metadata)
        self.source_name = self.meta.get("source_name", "Exp")

        # --- manual lines drawn by the user ---
        self.manual_lines = []

        # --- automatically detected polymers (Size-o-Matic) ---
        # Each polymer is a dict with:
        #   { "label", "mask", "centerline", "length", "mean_width" }
        self.polymers = []

        # --- centerlines (manual or automatic) ---
        self.centerlines = []
        # --- List of generated kymograms ---
        self.kymos = []

        # --- caches ---
        self._kymo_cache = {}
        self._panorama_cache = None

    # ============================================================
    #                   PHYSICAL METADATA
    # ============================================================

    @property
    def pixel_size_nm(self):
        """
        Returns the pixel size in nm/pixel.
        """
        return (
            self.meta.get("pixel_size_nm")
            or self.meta.get("pixel_size")
            or self.meta.get("pixel_size_x")
            or 1.0
        )

    @property
    def real_fps(self):
        """
        Returns the acquisition rate (frames/s).
        """
        return (
            self.meta.get("real_fps")
            or self.meta.get("fps")
            or self.meta.get("frame_rate_fps")
        )

    @property
    def time_per_frame(self):
        """
        Returns the time between frames in seconds.
        """
        fr = self.real_fps
        return 1.0 / fr if fr else None

    @property
    def total_time_s(self):
        """
        Returns the total video duration in seconds.
        """
        return self.meta.get("total_time_s")

    @property
    def n_frames(self):
        return len(self.stack)

    @property
    def shape(self):
        return self.stack.shape

    # ============================================================
    #                   MANUAL LINES
    # ============================================================

    def add_manual_line(self, pts):
        """
        pts : list of (x, y) in image coordinates.
        # pts : list of (x, y) in image coordinates.
        """
        self.manual_lines.append(list(pts))
        self.centerlines.append(list(pts))

    def delete_manual_line(self, idx):
        if 0 <= idx < len(self.manual_lines):
            del self.manual_lines[idx]
            if idx < len(self.centerlines):
                del self.centerlines[idx]

    # ============================================================
    #                   DETECTED POLYMERS (Size-o-Matic)
    # ============================================================

    def add_polymer(self, polymer_dict):
        """
        Adds an automatically detected polymer.
        polymer_dict must contain:
            { "label", "mask", "centerline", "length", "mean_width" }
        """
        self.polymers.append(polymer_dict)
        self.centerlines.append(polymer_dict["centerline"])

    def clear_polymers(self):
        self.polymers = []
        self.centerlines = [list(line) for line in self.manual_lines]

    def detect_polymers(self, min_size_px=50, elongation_thresh=2.0, sigma=1.0,
                        threshold_method="Otsu", sensitivity=1.0, frame_idx=None):
        """Detect candidate tubular polymers using filtering, thresholding + morphology.

Results are stored in self.polymers as dicts with keys: mask, label, bbox, centroid, centerline.
"""
        if frame_idx is None:
            frame_idx = getattr(self, "current_frame", 0)
        frame_idx = max(0, min(self.n_frames - 1, frame_idx))
        raw_img = self.stack[frame_idx].astype(np.float32)

        self.polymers = []
        detect_polymers(raw_img, min_size_px, elongation_thresh, sigma, threshold_method, sensitivity,
                        self.polymers)

        self._panorama_cache = None
        return self.polymers

    # ============================================================
    #                   KYMOGRAMAS
    # ============================================================

    def generate_kymograph(self, line, radius_px=0, method='mean', subpixel=False):
        """
        Generate a kymograph for a given line.
        Uses extract_kymograph(stack, line, meta).
        Caches results to keep the UI fast.
        """
        key = (tuple((int(x), int(y)) for x, y in line), int(radius_px), method, bool(subpixel))

        if key in self._kymo_cache:
            return self._kymo_cache[key]

        # Ensure normalized metadata (pixel size and frame rate / time per frame)
        meta_for_call = dict(self.meta) if self.meta else {}
        # Ensure pixel size (nm / pixel) is present
        meta_for_call.setdefault("pixel_size", self.pixel_size_nm)
        meta_for_call.setdefault("pixel_size_nm", self.pixel_size_nm)
        # Ensure real_fps presence if available
        if self.real_fps is not None:
            meta_for_call.setdefault("real_fps", self.real_fps)
            meta_for_call.setdefault("real_fps", self.real_fps)

        # Call extractor with guaranteed metadata
        kymo, axis_x_nm, axis_t_s = extract_kymograph(
            self.stack, line, meta_for_call, radius_px=radius_px, method=method)
        result = {
            "kymo": kymo,
            "axis_x_nm": axis_x_nm,
            "axis_t_s": axis_t_s
        }

        self._kymo_cache[key] = result
        return result

    # ============================================================
    #                   PANORAMA
    # ============================================================

    def build_panorama(self, mode='max'):
        """Build a panorama (projection) from the stack.

        mode: 'max' or 'mean'
        If drift offsets present in self.meta (drift_dx_px, drift_dy_px per frame) they will be used to place frames.
        """
        if self._panorama_cache is not None:
            return self._panorama_cache

        # Determine per-frame offsets from meta if available
        n = len(self.stack)
        offsets = None
        if 'drift_offsets_px' in self.meta:
            offsets = self.meta['drift_offsets_px']
            if len(offsets) != n:
                offsets = None
        elif 'drift_dx_px' in self.meta and 'drift_dy_px' in self.meta:
            dx = self.meta.get('drift_dx_px')
            dy = self.meta.get('drift_dy_px')
            if hasattr(dx, '__len__') and hasattr(dy, '__len__') and len(dx) == n and len(dy) == n:
                offsets = list(zip(dx, dy))

        H = self.stack.shape[1]
        W = self.stack.shape[2]

        if offsets is None:
            # simple projection matching original frame size
            if mode == 'max':
                pano = np.nanmax(self.stack, axis=0)
            else:
                pano = np.nanmean(self.stack, axis=0)
            self._pano_min_x = 0
            self._pano_min_y = 0
            self._panorama_cache = pano
            return pano

        # Compute required canvas size
        xs = [ox for ox, oy in offsets]
        ys = [oy for ox, oy in offsets]
        min_x = int(min(0, min(xs)))
        min_y = int(min(0, min(ys)))
        max_x = int(max(0, max(xs)))
        max_y = int(max(0, max(ys)))

        self._pano_min_x = min_x
        self._pano_min_y = min_y

        canvas_w = W + (max_x - min_x)
        canvas_h = H + (max_y - min_y)

        canvas = np.full((canvas_h, canvas_w), np.nan, dtype=np.float64)

        for i, frame in enumerate(self.stack):
            ox, oy = offsets[i]
            # top-left position in canvas
            x0 = int(ox - min_x)
            y0 = int(oy - min_y)
            x1 = x0 + W
            y1 = y0 + H
            # place frame
            sub = canvas[y0:y1, x0:x1]
            if mode == 'max':
                # combine with nanmax
                combined = np.fmax(np.nan_to_num(sub, nan=-np.inf), np.nan_to_num(frame, nan=-np.inf))
                combined[combined == -np.inf] = np.nan
                canvas[y0:y1, x0:x1] = combined
            else:
                # mean combination with counting
                if not hasattr(self, '_pano_acc'):
                    self._pano_acc = np.zeros_like(canvas, dtype=np.float64)
                    self._pano_cnt = np.zeros_like(canvas, dtype=np.int32)
                mask = ~np.isnan(frame)
                self._pano_acc[y0:y1, x0:x1][mask] += frame[mask]
                self._pano_cnt[y0:y1, x0:x1][mask] += 1

        if mode != 'max':
            with np.errstate(invalid='ignore', divide='ignore'):
                canvas = self._pano_acc / (self._pano_cnt + 1e-12)
            del self._pano_acc
            del self._pano_cnt

        self._panorama_cache = canvas
        return canvas

    # ============================================================
    #                   UTILITIES
    # ============================================================

    def get_frame(self, idx):
        """
        Returns the frame idx safely.
        """
        idx = max(0, min(idx, len(self.stack) - 1))
        return self.stack[idx]

    def get_centerlines(self):
        """
        Returns all centerlines (manual + automatic).
        """
        return self.centerlines

    def clear_cache(self):
        """
        Clears the cache of kymographs and panoramas.
        """
        self._kymo_cache = {}
        self._panorama_cache = None
        if hasattr(self, '_pano_acc'):
            del self._pano_acc
        if hasattr(self, '_pano_cnt'):
            del self._pano_cnt

    # ============================================================
    #                   SAVED KYMOGRAPHS
    # ============================================================

    def add_kymograph_from_line(self, line, label=None, radius_px=0, method='mean', subpixel=False):
        """
        Adds a kymograph from a given line.
        """
        result = self.generate_kymograph(line, radius_px=radius_px, method=method, subpixel=subpixel)

        # Associated frame for the kymo (first point of the line)
        # If the line is drawn on a specific frame, the canvas already knows which one:
        frame_idx = getattr(self, "current_frame", None)
        if frame_idx is None:
            frame_idx = 0

        # Base name of the experiment
        base = self.source_name

        # Name of the kymo
        kymo_id = len(self.kymos) + 1
        label = label or f"{base}_frame{frame_idx:03d}_kymo_{kymo_id:03d}"

        entry = {
            "label": label,
            "line": list(line),
            "frame_idx": frame_idx,
            "kymo": result["kymo"],
            "axis_x_nm": result["axis_x_nm"],
            "axis_t_s": result["axis_t_s"]
        }

        entry["pixel_size_nm"] = self.pixel_size_nm
        entry["fps"] = self.real_fps
        entry["time_per_frame_s"] = self.time_per_frame

        self.kymos.append(entry)
        return entry


    def delete_kymograph(self, idx):
        if 0 <= idx < len(self.kymos):
            del self.kymos[idx]

    def list_kymographs(self):
        return self.kymos

    def export_kymograph(self, idx, folder):
        import os, json, tifffile as tiff
        from preparatrium.core.session import default_filename, get_session_name
        entry = self.kymos[idx]
        base = os.path.join(folder, default_filename(entry["label"], "_" + entry["label"]) if get_session_name() else entry["label"])

        # TIFF
        tiff.imwrite(base + ".tif", entry["kymo"].astype(np.float32))

        # JSON
        meta_out = {
            "pixel_size_nm": self.pixel_size_nm,
            "fps": self.real_fps,
            "axis_x_nm": entry["axis_x_nm"].tolist(),
            "axis_t_s": entry["axis_t_s"].tolist(),
            "line_points": entry["line"]
        }
        with open(base + ".json", "w") as f:
            json.dump(meta_out, f, indent=2)

    def export_all_kymographs(self, folder):
        for i in range(len(self.kymos)):
            self.export_kymograph(i, folder)
