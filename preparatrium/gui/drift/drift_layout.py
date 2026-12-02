"""Drift panel layout: the control column (left) and the two video panels (right).

Part of DriftWindow: methods split from gui/drift_panel.py during the reorganization (code unchanged).
"""
from PySide6.QtWidgets import QWidget, QLabel, QVBoxLayout, QHBoxLayout, QGridLayout, QSizePolicy, QSizePolicy
from PySide6.QtCore import Qt
from preparatrium.gui.styles.app_theme import section_title
from preparatrium.gui.utils import HelpIcon, get_help_text


class DriftLayoutMixin:
    """Drift panel layout: the control column (left) and the two video panels (right)."""

    def _build_left_column(self, grid):
        # ------------------------------------------------------------
        # LEFT COLUMN — ALL CONTROLS
        # ------------------------------------------------------------

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(10, 10, 10, 10)
        left_layout.setSpacing(16)

        # LOAD + TRIM CONTROLS
        load_trim_box = QVBoxLayout()
        load_trim_box.setSpacing(10)
        
        # Loader title with help button
        loader_title_row = QHBoxLayout()
        loader_title_row.addWidget(section_title("Loader"))
        loader_title_row.addWidget(HelpIcon(get_help_text("loader")))
        loader_title_row.addStretch()
        load_trim_box.addLayout(loader_title_row)
        
        load_trim_box.addWidget(self.btn_load)

        trim_start_row = QHBoxLayout()
        trim_start_row.addWidget(QLabel("Start"))
        trim_start_row.addWidget(self.trim_start, 1)
        trim_start_row.addWidget(self.label_trim_start)
        load_trim_box.addLayout(trim_start_row)

        trim_end_row = QHBoxLayout()
        trim_end_row.addWidget(QLabel("End"))
        trim_end_row.addWidget(self.trim_end, 1)
        trim_end_row.addWidget(self.label_trim_end)
        load_trim_box.addLayout(trim_end_row)

        # Video trimming title with help button (centered)
        trimming_title_row = QHBoxLayout()
        trimming_title_row.addStretch()
        trimming_title_row.addWidget(section_title("Video trimming"))
        trimming_title_row.addWidget(HelpIcon(get_help_text("video_trimming")))
        trimming_title_row.addStretch()
        
        load_trim_box.addLayout(trimming_title_row)
        trim_buttons_row = QHBoxLayout()
        trim_buttons_row.addWidget(self.btn_trim)
        trim_buttons_row.addWidget(self.btn_restore)
        load_trim_box.addLayout(trim_buttons_row)

        

        left_layout.addLayout(load_trim_box)

        # PROCESSING CONTROLS (ECC, TM, etc.)
        processing_box = QVBoxLayout()
        processing_box.setSpacing(12)
        
        # Processing controls title with help button
        processing_controls_row = QHBoxLayout()
        processing_controls_row.addWidget(section_title("Processing controls"))
        processing_controls_row.addWidget(HelpIcon(get_help_text("processing_controls")))
        processing_controls_row.addStretch()
        processing_box.addLayout(processing_controls_row)

        processing_buttons = [
            self.btn_align_initial_ecc, self.btn_align_initial_ecc_seq,
            self.btn_align_tm, self.btn_align_tm_seq, self.btn_drift_plot,
            self.btn_align_particle, self.btn_clear_points, self.btn_accept_preview,
            self.btn_discard_preview, self.btn_save_aligned,
        ]

        controls_grid = QGridLayout()
        controls_grid.setHorizontalSpacing(10)
        controls_grid.setVerticalSpacing(10)
        for index, button in enumerate(processing_buttons):
            button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            controls_grid.addWidget(button, index // 2, index % 2)

        processing_box.addLayout(controls_grid)
        
        # Processing tools title with help button (before kymo and movitrack buttons)
        processing_tools_row = QHBoxLayout()
        processing_tools_row.addWidget(section_title("Processing tools"))
        processing_tools_row.addWidget(HelpIcon(get_help_text("processing_tools")))
        processing_tools_row.addStretch()
        processing_box.addLayout(processing_tools_row)
        
        # Add kymo and movitrack buttons in a separate grid
        tools_grid = QGridLayout()
        tools_grid.setHorizontalSpacing(10)
        tools_grid.setVerticalSpacing(10)
        self.btn_open_kymo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.btn_open_movitrack.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        tools_grid.addWidget(self.btn_open_kymo, 0, 0)
        tools_grid.addWidget(self.btn_open_movitrack, 0, 1)
        processing_box.addLayout(tools_grid)

        particle_box = QVBoxLayout()
        particle_box.addWidget(QLabel(
            "Fine particle tracking: click a point on the current video, then click again "
            "to set its influence area. Add more points; their mean motion corrects the drift."))
        pt_row2 = QHBoxLayout()
        pt_row2.addWidget(QLabel("Default radius (px):"))
        pt_row2.addWidget(self.spin_point_radius)
        pt_row2.addWidget(QLabel("Search (px):"))
        pt_row2.addWidget(self.spin_pt_search)
        pt_row2.addWidget(QLabel("Min score:"))
        pt_row2.addWidget(self.spin_pt_minscore)
        particle_box.addLayout(pt_row2)
        processing_box.addLayout(particle_box)

        # Video display tools title with help button
        video_display_row = QHBoxLayout()
        video_display_row.addWidget(section_title("Video display tools"))
        video_display_row.addWidget(HelpIcon(get_help_text("video_display_tools")))
        video_display_row.addStretch()
        processing_box.addLayout(video_display_row)

        # Annotation controls
        annotation_layout = QGridLayout()
        annotation_layout.setHorizontalSpacing(10)
        annotation_layout.setVerticalSpacing(8)
        annotation_layout.addWidget(self.checkbox_overlay, 0, 0)
        annotation_layout.addWidget(self.checkbox_overlay_frame, 0, 1)
        annotation_layout.addWidget(QLabel("Text size"), 1, 0)
        annotation_layout.addWidget(self.combo_overlay_text_size, 1, 1)
        annotation_layout.addWidget(QLabel("Text color"), 2, 0)
        annotation_layout.addWidget(self.combo_overlay_text_color, 2, 1)
        annotation_layout.addWidget(self.checkbox_scale_bar, 3, 0)
        annotation_layout.addWidget(self.checkbox_display_speed, 3, 1)
        annotation_layout.addWidget(QLabel("Scale bar color"), 4, 0)
        annotation_layout.addWidget(self.combo_scale_bar_color, 4, 1)
        annotation_layout.addWidget(QLabel("Video palette"), 5, 0)
        annotation_layout.addWidget(self.combo_color_palette, 5, 1)

        processing_box.addLayout(annotation_layout)
        left_layout.addLayout(processing_box)

        # Progress + Status
        left_layout.addWidget(self.progress)
        left_layout.addWidget(self.status_label)

        grid.addWidget(left_panel, 0, 0)

    def _build_right_column(self, grid):
        # ------------------------------------------------------------
        # RIGHT COLUMN — VIDEOS STACKED VERTICALLY
        # ------------------------------------------------------------

        right_panel = QWidget()
        right_panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)

        # CURRENT STACK PANEL
        title_current = section_title("Current stack")
        title_current.setAlignment(Qt.AlignCenter)

        current_panel = QWidget()
        
        current_v = QVBoxLayout(current_panel)
        current_v.setSpacing(0)
        current_v.setContentsMargins(0, 0, 0, 0)
        current_v.addWidget(title_current)
        current_v.addWidget(self.label_current)
        current_v.setStretch(1, 1)

        slider_row_current = QHBoxLayout()
        slider_row_current.addWidget(self.slider_current)
        current_v.addLayout(slider_row_current)

        right_layout.addWidget(current_panel)
        right_layout.setStretch(0, 1)

        # PROCESSED STACK PANEL
        title_processed = section_title("Processed stack preview")
        title_processed.setAlignment(Qt.AlignCenter)

        processed_panel = QWidget()
        
        processed_v = QVBoxLayout(processed_panel)
        processed_v.setSpacing(0)
        processed_v.setContentsMargins(0, 0, 0, 0)
        processed_v.addWidget(title_processed)
        processed_v.addWidget(self.label_processed)
        processed_v.setStretch(1, 1)

        slider_row_processed = QHBoxLayout()
        slider_row_processed.addWidget(self.slider_processed)
        processed_v.addLayout(slider_row_processed)

        right_layout.addWidget(processed_panel)
        right_layout.setStretch(1, 1)

        grid.addWidget(right_panel, 0, 1)
        grid.setRowStretch(0, 1)
        grid.setColumnStretch(1, 10)
