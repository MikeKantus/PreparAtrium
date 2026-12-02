# Help descriptions for all UI elements
# Easy to modify and maintain in one place

HELP_DESCRIPTIONS = {
    # File browser
    "file_path": "Choose the folder containing the files to be processed, not the files themselves. Up leads to the parent folder." ,
    "asd_to_stack": "Choose how to display ASD files: first image only (fast) or full stack (all frames)",
    "extract_asd": "Convert and export selected ASD files to TIFF and JSON format",
    
    # Templates
    "template_builder": "Create, load, save, or manage processing templates. Select the operation from the list and click 'add' to include it in the list. Use the button 'Apply template' to apply sequentially all the operations. Only the last addition can be sequentially removed from the list. The resulting list can be saved for future sessions. The history will record the template used.",
    
    # Advanced filters
    "advanced_leveling": "Use line leveling to correct for height offsets and tilts in the AFM data",
    "advanced_smoothing": "Apply Gaussian or median filtering to reduce noise and smooth the data. The kernel option allows to increase the grid used. Activate remove spikes to eliminate outlier points. The resulting  To remove a line, activate the button by clicking over it and then click on the line in the video to remove it. Undo will only work once.",
    "advanced_flattening": "Fit and subtract polynomial surfaces from the data to flatten the images into a plane. ",
    "advanced_actions": "Accept preview will convert the temporal changes into the final processed data. Restart will discard the changes and revert to the original data.",
    
    # Display
    "display_options": "Configure visualization settings for the video preview. ",
    #"threshold_adjust": "Adjust the lower and upper brightness thresholds to control the contrast range displayed",
    
    # Load/Save
    "load_from": "Import video or AFM data from files or folders",
    "send_to": "Export processed data to Drift Panel or analysis tools",
    
    # Playback - Speed
    "speed_control": "Adjust video playback speed (1.0 = normal, 2.0 = 2x faster, 0.5 = half speed)",
    
    # Drift panel sections
    "loader": "Load video files into the drift correction panel for processing",
    "video_trimming": "Trim the video by setting start and end frames to define the working range",
    "processing_controls": "Apply drift correction algorithms: ECC alignment, template matching, and particle tracking",
    "processing_tools": "Access additional processing tools like kymograph analysis and MoviTrack integration",
    "video_display_tools": "Configure video display options including timestamps, frame numbers, and visual overlays",
    
    # Kymograph panel sections
    "extracted_kymographs": "List of all kymographs extracted from the current video",
    "kymo_video": "Main video display for kymograph extraction",
    "delete_last_line": "Remove the most recently drawn line from the kymograph analysis",
    
    # Kymograph manager sections
    "kymo_controls": "Control panel for kymograph analysis settings and operations",
    "kymo_navigation": "Navigate between multiple kymographs in the current session",
    "manual_picking": "Manually select lines on the kymograph for detailed analysis",
    "kymo_reset": "Reset all analysis and start fresh with the current kymograph",
    "kymo_slopes": "List of detected slopes from automatic or manual analysis",
    "kymo_saved": "Saved slopes that have been accepted for further analysis",
}


def get_help_text(widget_name):
    """Get help description for a widget by name."""
    return HELP_DESCRIPTIONS.get(widget_name, "")

