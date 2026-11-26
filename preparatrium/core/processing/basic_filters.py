"""'Apply filters' of the AFM loader: playNano plane/line leveling, histogram clipping, polynomial flatten.

Moved from gui/afm_loader.py during the reorganization (code unchanged).
"""
import numpy as np
from playnano.processing.filters import remove_plane, row_median_align, polynomial_flatten


def apply_basic_filters(stack, level_method, flat_method, low, high):
    """Filter every frame in place. Returns (stack, None) or (None, status message)."""
    for i in range(stack.shape[0]):
        frame = stack[i]

        # LEVELING
        if level_method == "Plane":
            frame = remove_plane(frame)
        elif level_method == "Line":
            frame = row_median_align(frame)

        # FLATTEN
        if flat_method == "Histogram":
            if high <= low:
                return None, "Histogram upper must be > lower"
            low_value, high_value = np.percentile(frame, [low, high])
            frame = np.clip(frame, low_value, high_value)
        elif flat_method == "Polynomial":
            frame = polynomial_flatten(frame, order=2)
        stack[i] = frame

    return stack, None
