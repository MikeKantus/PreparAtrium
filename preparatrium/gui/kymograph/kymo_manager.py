# gui/kymo_manager.py
# Manager for coordinating kymograph analysis, including file handling, in-memory kymos, and user interactions.
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider, TextBox, RectangleSelector, RadioButtons

from preparatrium.core.kymograph.controller import KymoController
from preparatrium.gui.kymograph.kymo_analyzer import KymoAnalyzer
from preparatrium.gui.kymograph.kymo_manager_controls import KymoControlsMixin
from preparatrium.gui.kymograph.kymo_manager_lists import KymoSlopeListsMixin
from preparatrium.gui.utils.help_descriptions import get_help_text


import logging

logger = logging.getLogger(__name__)


class KymoManager(KymoControlsMixin, KymoSlopeListsMixin):
    def __init__(self, file_paths=None, pixel_size=None, kymo_array=None, kymo_arrays=None, metadata=None):
        """
        KymoManager supports two modes:
        - file-based: pass file_paths (list) and pixel_size (float) to load kymos from disk
                - memory-based: pass kymo_array or kymo_arrays and optional metadata (dict) to load
                    one or more in-memory kymographs without disk I/O.
        """
        # Normalize inputs
        self.file_paths = list(file_paths) if file_paths else []
        self.pixel_size = pixel_size
        self.current_index = 0

        # In-memory kymo support
        self._in_memory_kymos = []
        self._kymo_metadata = dict(metadata) if metadata is not None else {}
        if kymo_arrays is not None:
            self._in_memory_kymos = [np.asarray(kymo, dtype=float) for kymo in kymo_arrays]
        elif kymo_array is not None:
            self._in_memory_kymos = [np.asarray(kymo_array, dtype=float)]
        if self._in_memory_kymos:
            # Prefer metadata pixel_size if provided
            if self.pixel_size is None:
                self.pixel_size = self._kymo_metadata.get("pixel_size") or self._kymo_metadata.get("pixel_size_nm")

        # State per file
        self.kymo_states = {}

        # Current state (analysis)
        self.detected_ys = None
        self.detected_values = None
        self.detected_segments = []
        self.accepted_segments = set()

        self.manual_fit_mode = False
        self.manual_pick_mode = False
        self.profile_pick_mode = False
        self.pick_start = None
        self.pick_end = None

        # List of lines (slopes)
        self.lines = []
        self.next_line_id = 0

        # Saved slopes
        self.pinned_values = []
        self.slope_list_offset = 0
        self.saved_list_offset = 0

        # Template profiles
        self.profiles = []
        self.active_profile = None
        self.profile_colors = ['yellow', 'cyan', 'magenta', 'orange', 'white']

        # Create main figure and axes
        self.fig = plt.figure(figsize=(15, 10))

        # Layout: controls, image, profile, list
        self.ax_controls = plt.axes([0.02, 0.20, 0.22, 0.72])
        self.ax_controls.set_xticks([])
        self.ax_controls.set_yticks([])
        self.ax_controls.set_title("Controls")
        
        # Add help button for Controls title
        ax_help_controls = plt.axes([0.18, 0.95, 0.04, 0.04])
        self.button_help_controls = Button(ax_help_controls, '?')
        self.button_help_controls.on_clicked(lambda e: self._show_help("kymo_controls"))
        
        self.ax_metadata = plt.axes([0.02, 0.02, 0.22, 0.14])
        self.ax_metadata.set_axis_off()
        self.ax_metadata.set_title("Metadata", loc="left")

        self.ax_img = plt.axes([0.28, 0.38, 0.57, 0.48])
        self.ax_len = plt.axes([0.28, 0.08, 0.57, 0.20])

        # Panel for boxplot of saved slopes
        self.ax_boxplot = plt.axes([0.70, 0.10, 0.15, 0.15])
        self.ax_boxplot.set_xticks([])
        self.ax_boxplot.set_yticks([])
        self.ax_boxplot.set_title("Slope distribution", fontsize=5)

        self.ax_kymo_index = self.fig.add_axes([0.73, 0.91, 0.20, 0.04])
        self.ax_kymo_index.set_axis_off()

        # Slopes panel (top)
        self.ax_list = plt.axes([0.88, 0.52, 0.10, 0.34])
        self.ax_list.set_xticks([])
        self.ax_list.set_yticks([])
        self.ax_list.set_title("Slopes")
        
        # Help button for Slopes
        ax_help_slopes = plt.axes([0.985, 0.83, 0.04, 0.04])
        self.button_help_slopes = Button(ax_help_slopes, '?')
        self.button_help_slopes.on_clicked(lambda e: self._show_help("kymo_slopes"))

        # Saved slopes panel (bottom)
        self.ax_pinned = plt.axes([0.88, 0.08, 0.10, 0.34])
        self.ax_pinned.set_xticks([])
        self.ax_pinned.set_yticks([])
        self.ax_pinned.set_title("Saved")
        
        # Help button for Saved
        ax_help_saved = plt.axes([0.985, 0.40, 0.04, 0.04])
        self.button_help_saved = Button(ax_help_saved, '?')
        self.button_help_saved.on_clicked(lambda e: self._show_help("kymo_saved"))
        self.ax_list_scroll = plt.axes([0.865, 0.52, 0.010, 0.34])
        self.slider_list_scroll = Slider(self.ax_list_scroll, '', 0, 1, valinit=0, valstep=1, orientation='vertical')
        self.slider_list_scroll.on_changed(self._set_slope_list_offset)
        self.ax_pinned_scroll = plt.axes([0.865, 0.08, 0.010, 0.34])
        self.slider_pinned_scroll = Slider(self.ax_pinned_scroll, '', 0, 1, valinit=0, valstep=1, orientation='vertical')
        self.slider_pinned_scroll.on_changed(self._set_saved_list_offset)

        self.analyzer = KymoAnalyzer(self.ax_img, self.ax_len)
        self.controller = KymoController(self.analyzer)

        self.roi_selector = None
        self.roi_active = False

    def _show_help(self, help_key):
        """Show help text for the given key by displaying it in the controls area."""
        help_text = get_help_text(help_key)
        if help_text:
            # Show help text in the controls area
            self.ax_controls.clear()
            self.ax_controls.set_xticks([])
            self.ax_controls.set_yticks([])
            self.ax_controls.set_title("Controls")
            # Display help text temporarily
            self.ax_controls.text(0.5, 0.5, help_text, ha='center', va='center', 
                                  fontsize=8, wrap=True, color='white')
            self.fig.canvas.draw_idle()
            # Schedule to clear the help text after a delay
            self.help_timer = self.fig.canvas.new_timer(interval=3000)
            self.help_timer.add_callback(self._clear_help)
            self.help_timer.start()

    def _clear_help(self):
        """Clear the help text from the controls area."""
        if hasattr(self, 'help_timer'):
            self.help_timer.stop()
        self.ax_controls.clear()
        self.ax_controls.set_xticks([])
        self.ax_controls.set_yticks([])
        self.ax_controls.set_title("Controls")
        # Rebuild controls
        self.build_controls()
        self.fig.canvas.draw_idle()

        self.build_controls()
        self._draw_metadata()

        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        self.fig.canvas.mpl_connect('pick_event', self.on_pick)

        # If in-memory kymographs were provided, load the first one and enable navigation.
        if self._in_memory_kymos:
            try:
                self.load_current_kymo()
                plt.show(block=False)
                return
            except Exception as e:
                logger.warning("KymoManager: failed to load in-memory kymo: %s", e)

        # Otherwise, continue file-based initialization
        self.load_current_kymo()
        plt.show()

    def update_kymo_index_label(self):
        total = len(self._in_memory_kymos) or len(self.file_paths)
        current = self.current_index + 1
        self.ax_kymo_index.clear()
        self.ax_kymo_index.set_axis_off()
        self.ax_kymo_index.text(
            0.5, 0.5,
            f"Kymo {current} of {total}",
            ha='center', va='center', fontsize=12
        )

    def load_current_kymo(self):
        if self._in_memory_kymos:
            if self.current_index < 0 or self.current_index >= len(self._in_memory_kymos):
                return
            time_per_frame = self._kymo_metadata.get('time_per_frame')
            if time_per_frame is None:
                frame_rate = self._kymo_metadata.get('real_fps') or self._kymo_metadata.get('real_FPS') or self._kymo_metadata.get('fps') or self._kymo_metadata.get('frame_rate')
                time_per_frame = 1.0 / frame_rate if frame_rate else 1.0
            pixel_size = self.pixel_size or self._kymo_metadata.get('pixel_size') or self._kymo_metadata.get('pixel_size_nm') or 1.0
            self.controller.load_kymo_array(
                self._in_memory_kymos[self.current_index], pixel_size, time_per_frame
            )
            self.update_kymo_index_label()
            self._draw_metadata()
            return
        if not self.file_paths or self.current_index < 0 or self.current_index >= len(self.file_paths):
            return
        path = self.file_paths[self.current_index]
        self.controller.load_kymo(path, self.pixel_size)
        self.update_kymo_index_label()
        self._draw_metadata()

    def prev_kymo(self, event=None):
        total = len(self._in_memory_kymos) or len(self.file_paths)
        if total and self.current_index > 0:
            self.current_index -= 1
            self.load_current_kymo()

    def next_kymo(self, event=None):
        total = len(self._in_memory_kymos) or len(self.file_paths)
        if total and self.current_index < total - 1:
            self.current_index += 1
            self.load_current_kymo()


        # Detection will use this value in the next run.


    def run_detection(self, event=None):
        self.controller.profiles = self.profiles
        ys, xl, xr, values = self.controller.detect_polymer_edges()
        if ys is None or len(ys) == 0:
            self.detected_ys = None
            self.detected_values = None
            self.detected_segments = []
            self.accepted_segments = set()
            self.lines = []
            self._draw_slope_lists()
            return

        self.detected_ys = ys
        self.detected_values = values
        self.detected_segments = list(self.controller.detect_slope_segments(ys, values))
        self.accepted_segments = set()

        image = self.controller.apply_brightness_contrast(self.controller.kymo_roi)
        self.analyzer.draw_image(
            image, pixel_size=self.controller.pixel_size,
            time_per_frame=self.controller.time_per_frame,
        )
        self.analyzer.draw_edges(
            ys, xl, xr, self.controller.pixel_size, self.controller.time_per_frame,
        )
        self.analyzer.draw_length_plot(ys, values, self.controller.time_per_frame)
        self.analyzer.draw_slope_markers(
            ys, values, self.detected_segments, self.accepted_segments,
            self.controller.time_per_frame,
        )
        self._rebuild_slope_list()


    def _draw_metadata(self):
        self.ax_metadata.clear()
        self.ax_metadata.set_axis_off()
        self.ax_metadata.set_title("Metadata", loc="left")
        metadata = self._kymo_metadata
        rows = (
            ("Frames", self.controller.kymo_raw.shape[0] if self.controller.kymo_raw is not None else "-"),
            ("Pixel size", metadata.get("pixel_size_nm") or metadata.get("pixel_size") or self.pixel_size or "-"),
            ("X range (nm)", metadata.get("x_range_nm", "-")),
            ("FPS", metadata.get("real_fps") or metadata.get("real_FPS") or metadata.get("fps") or metadata.get("frame_rate") or "-"),
            ("Channel", metadata.get("channel", "-")),
        )
        for row, (label, value) in enumerate(rows):
            self.ax_metadata.text(0.02, 0.88 - row * 0.18, f"{label}: {value}", transform=self.ax_metadata.transAxes, va='top')


    def refresh_plots(self):
        if self.controller.kymo_roi is not None:
            img = self.controller.apply_brightness_contrast(self.controller.kymo_roi)
            self.analyzer.draw_image(img, pixel_size=self.pixel_size, time_per_frame=self.controller.time_per_frame)
        self.fig.canvas.draw_idle()

    def on_click(self, event):
        if event.inaxes is self.ax_list and event.xdata is not None and event.ydata is not None:
            row = int(round((0.94 - event.ydata) / 0.10))
            available_lines = [line for line in self.lines if line['index'] not in self.accepted_segments]
            line_position = self.slope_list_offset + row
            if 0 <= row < 9 and line_position < len(available_lines):
                line_index = available_lines[line_position]['index']
                if event.xdata < 0.16:
                    self.accepted_segments.add(line_index)
                elif event.xdata > 0.80:
                    self.accepted_segments.discard(line_index)
                self._draw_slope_lists()
            return
        if not self.manual_pick_mode or event.inaxes is not self.ax_img:
            return
        if event.xdata is None or event.ydata is None:
            return

        point = (event.xdata, event.ydata)
        if self.pick_start is None:
            self.pick_start = point
            self.analyzer.draw_manual_line(point, point, color='w')
            return

        self.pick_end = point
        ys_pix, xs_pix = self.controller.manual_pick_profile(self.pick_start, self.pick_end)
        if len(ys_pix) > 0:
            values = self.controller.kymo_roi[ys_pix, xs_pix] * self.controller.pixel_size
            self.detected_ys = ys_pix
            self.detected_values = values
            self.analyzer.draw_manual_line(self.pick_start, self.pick_end, color='w')
            self.analyzer.draw_length_plot(ys_pix, values, self.controller.time_per_frame)
            if len(ys_pix) >= 2:
                fit = self.controller.compute_fit_for_segment(ys_pix, values, 0, len(ys_pix) - 1)
                if fit is not None:
                    self.lines.append({
                        "index": self.next_line_id,
                        "segment": (0, len(ys_pix) - 1),
                        "slope": fit[0],
                    })
                    self.next_line_id += 1
                    self._draw_slope_lists()

        self.pick_start = None
        self.pick_end = None
        self.fig.canvas.draw_idle()

    def on_pick(self, event):
        artist = event.artist
        gid = None
        if hasattr(artist, "get_gid"):
            gid = artist.get_gid()
        if gid is None:
            return

        if gid.startswith("del_"):
            line_id = int(gid.split("_")[1])
            self.delete_line(line_id)
        elif gid.startswith("pin_"):
            line_id = int(gid.split("_")[1])
            self.pin_values(line_id)

