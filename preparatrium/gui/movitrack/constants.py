"""MoviTrack window settings: vector step, grid presets, flow modes, angle colour maps.

Moved from preparatrium/gui/movitrack/movitrack_window.py during the reorganization (code unchanged).
"""
VECTOR_STEP = 20
GRID_PRESETS = {"32 x 32": (32, 32), "64 x 64": (64, 64)}
FLOW_FIRST_LAST = "First → last frame (total displacement)"
FLOW_CONSECUTIVE = "Consecutive frames (mean per frame step)"
ANGLE_PALETTES = ["hsv", "twilight", "twilight_shifted", "turbo", "viridis",
                  "plasma", "jet", "rainbow", "coolwarm", "cividis"]
