"""'Advanced filters' of the AFM loader: robust plane, line leveling, median, despike, smoothing.

Moved from gui/afm_loader.py during the reorganization (code unchanged).
"""
from preparatrium.core.processing.plane_level import plane_fit_subtract
from preparatrium.core.processing.line_level import line_level
from preparatrium.core.processing.median import median_filter
from preparatrium.core.processing.despike import despike_outliers
from preparatrium.core.processing.smoothing import smooth_filter

# Line leveling choices of the panel -> (method, fit)
LINE_OPTIONS = {
    "Median offset": ("median", "offset"),
    "Median slope": ("median", "slope"),
    "Mean offset": ("mean", "offset"),
    "Mean slope": ("mean", "slope"),
}


def apply_advanced_pipeline(stack, line_setting, *, plane, plane_order, plane_iterations, median, median_size,
                            despike, despike_sigma, despike_neighborhood, smooth_method, smooth_sigma,
                            smooth_size, smooth_order):
    """Filter every frame of `stack` in place (same order as the panel) and return it."""

    for index, frame in enumerate(stack):
        if plane:
            frame = plane_fit_subtract(
                frame,
                order=plane_order,
                robust=True,
                iters=plane_iterations,
            )
        if line_setting is not None:
            frame = line_level(frame, method=line_setting[0], fit=line_setting[1])
        if median:
            frame = median_filter(frame, size=median_size)
        if despike:
            frame, mask_pix, mask_line = despike_outliers(
                frame,
                k_sigma=float(despike_sigma),
                neigh=despike_neighborhood,
        )

        frame = smooth_filter(
            frame, smooth_method, sigma=smooth_sigma,
            size=smooth_size, polyorder=smooth_order,
        )
        stack[index] = frame

    return stack
