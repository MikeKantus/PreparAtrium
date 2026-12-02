"""Loader output: send to drift / MoviTrack, save video + metadata, save single frame.

Part of AFMLoaderWidget: methods split from gui/afm_loader.py during the reorganization (code unchanged).
"""
import os
import numpy as np
import cv2
from PySide6.QtWidgets import QPushButton, QHBoxLayout, QGroupBox, QVBoxLayout
from preparatrium.gui.movitrack.movitrack_window import MoviTrackWindow
from preparatrium.gui.utils import HelpIcon, get_help_text
from preparatrium.core.export.video import write_avi, write_metadata_json
from preparatrium.core.export.frames import frame_metadata, write_frame_image, write_frame_metadata
from preparatrium.core.session import get_session_name, default_filename
from preparatrium.gui.widgets.file_dialogs import save_dialog


import logging

logger = logging.getLogger(__name__)


class SavePanelMixin:
    """Loader output: send to drift / MoviTrack, save video + metadata, save single frame."""

    # -------------------------
    # Send / Save
    # -------------------------
    def send_to_drift(self):
        stack = self.current_stack if self.current_stack is not None else self.original_stack
        meta = self.meta

        if stack is None:
            self.status_label.setText("No stack to send")
            return

        if self.main_window is not None:
            self.main_window.load_afm(stack, meta)
            self.main_window.open_drift_panel()   # ← THIS IS THE KEY
            self.status_label.setText("Sent stack to drift panel")
        else:
            self.status_label.setText("ERROR: main_window not assigned")

    def open_movitrack(self):
        if self.current_stack is None:
            self.status_label.setText("No current stack available")
            return
    
        
        self.movitrack_window = MoviTrackWindow(stack=self.current_stack, meta=self.meta)
        self.movitrack_window.show()

    def save_metadata_and_video(self):
        if self.current_stack is None:
            self.status_label.setText("No processed stack to save")
            return

        last_dir = self.meta.get("last_save_video_dir", "")

        # === Default filename based on first frame ===
        default_name = "video"

        # If there is frame metadata, use the timestamp of the first frame
        fm = self.meta.get("frame_metadata")
        if isinstance(fm, list) and len(fm) > 0:
            ts = fm[0].get("timestamp")
            if ts is not None:
                # Clean the timestamp so it can be used as a file name
                safe_ts = str(ts).replace(":", "-").replace(" ", "_")
                default_name = f"{safe_ts}"

        default_name = "video"
        if get_session_name():
            default_name = default_filename("video", "")
        default_path = os.path.join(last_dir, default_name + ".avi")

        # Dialog with a default name
        path, _ = save_dialog(
            self,
            "afm_save_video",
            "Save video",
            default_path,
            "AVI Files (*.avi);;MP4 Files (*.mp4)"
        )
        if not path:
            return

        self.meta["last_save_video_dir"] = os.path.dirname(path)

        folder = os.path.dirname(path)
        meta_path = os.path.splitext(path)[0] + "_metadata.json"
        
        # Save metadata for both videos
        try:
            write_metadata_json(meta_path, self.meta)
        except Exception as e:
            self.status_label.setText(f"Error saving metadata: {e}")
            return

        try:
            stack = np.asarray(self.current_stack)
            
            # Determine output size from overlays (to maintain consistency)
            H, W = self._overlay_frame(stack[0], 0, self.SAVE_TARGET).shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
            fps = self._base_fps() * self.speed_multiplier
            
            # Save raw video (without overlays)
            raw_path = os.path.splitext(path)[0] + "_raw.avi"
            write_avi(raw_path, fourcc, fps, (W, H),
                      (self._raw_frame(frame, index, self.SAVE_TARGET) for index, frame in enumerate(stack)))
            
            # Save video with all overlays (timestamp, frame number, display speed, scale bar)
            overlay_path = os.path.splitext(path)[0] + "_with_overlays.avi"
            write_avi(overlay_path, fourcc, fps, (W, H),
                      (self._overlay_frame(frame, index, self.SAVE_TARGET) for index, frame in enumerate(stack)))
            
            self.status_label.setText(f"Saved 3 files: metadata to {meta_path}, raw video to {raw_path}, video with overlays to {overlay_path}")
            
        except Exception as e:
            self.status_label.setText(f"Error saving video: {e}")
            return
        
        logger.info("%s", self.meta.get("frame_metadata"))

    def save_frame_and_metadata(self):
        """Save the frame currently shown (with overlays) as PNG plus a metadata JSON."""
        base = self.processed_stack if self.processed_stack is not None else self.current_stack
        if base is None:
            self.status_label.setText("No frame to save")
            return

        # Stop playback so the saved frame is the one on screen
        if self._timer.isActive():
            self.stop_play()

        idx = max(0, min(self.current_frame, len(base) - 1))
        last_dir = self.meta.get("last_save_video_dir", "")
        name = default_filename("frame", "") + f"_frame{idx + 1:04d}"
        path, _ = save_dialog(
            self, "afm_save_frame", "Save frame", os.path.join(last_dir, name + ".png"),
            "PNG Files (*.png);;TIFF Files (*.tif)"
        )
        if not path:
            return
        if not os.path.splitext(path)[1]:
            path += ".png"
        self.meta["last_save_video_dir"] = os.path.dirname(path)

        try:
            write_frame_image(path, self._overlay_frame(base[idx], idx, self.SAVE_TARGET))
            write_frame_metadata(path, frame_metadata(self.meta, idx))
        except Exception as e:
            self.status_label.setText(f"Error saving frame: {e}")
            return
        self.status_label.setText(f"Saved frame {idx + 1} and metadata to {path}")

    def _build_save(self):
        # ============================================================
        #  D1 — SAVE + DRIFT
        # ============================================================

        self.group_send_to = QGroupBox("Send To")
        self.group_send_to.setStyleSheet("""
            QGroupBox {
                background-color: rgba(240, 255, 255, 50);
                border: 1px solid rgba(200, 200, 150, 200);
                border-radius: 4px;
                margin-top: 4px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 6px;
                padding: 0 3px;
            }
        """)
        
        layout_ST = QHBoxLayout()
        layout_ST.setContentsMargins(4, 4, 4, 4)
        layout_ST.setSpacing(4)

        # Add help icon at the start
        layout_ST.addWidget(HelpIcon(get_help_text("send_to")))
        
        self.btn_send = QPushButton("Drift correction")
        self.btn_open_movitrack = QPushButton("MoviTrack")
        self.btn_save = QPushButton("Save Video")
        self.btn_save_frame = QPushButton("Save frame")

        layout_ST.addWidget(self.btn_send)
        layout_ST.addWidget(self.btn_open_movitrack)
        layout_ST.addWidget(self.btn_save)
        layout_ST.addWidget(self.btn_save_frame)

        self.group_send_to.setLayout(layout_ST)       

        self.group_load_from = QGroupBox("Load from")
        self.group_load_from.setStyleSheet("""
            QGroupBox {
                background-color: rgba(255, 240, 255, 50);
                border: 1px solid rgba(200, 150, 200, 200);
                border-radius: 4px;
                margin-top: 4px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 6px;
                padding: 0 3px;
            }
        """)
        
        layout_load = QHBoxLayout()
        layout_load.setContentsMargins(4, 4, 4, 4)
        layout_load.setSpacing(4)
        
        # Add help icon at the start
        layout_load.addWidget(HelpIcon(get_help_text("load_from")))
        
        self.btn_load_video = QPushButton("Video...")
        self.btn_video_calibration = QPushButton("Video calibration...")
        self.btn_video_calibration.setEnabled(False)
        layout_load.addWidget(self.btn_load_video)
        layout_load.addWidget(self.btn_video_calibration)
        
        self.group_load_from.setLayout(layout_load)
