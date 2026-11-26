"""Processing templates: the operation table, applying a template to a stack, JSON read/write.

Moved from gui/afm_loader.py during the reorganization (code unchanged).
"""
import json
import numpy as np
from playnano.processing.filters import polynomial_flatten

from preparatrium.core.processing.plane_level import plane_fit_subtract
from preparatrium.core.processing.line_level import line_level
from preparatrium.core.processing.median import median_filter
from preparatrium.core.processing.despike import despike_outliers
from preparatrium.core.processing.smoothing import smooth_filter

# Operations offered in the template builder: label -> (op, default params)
TEMPLATE_OPERATIONS = {
    "Plane leveling": ("plane", {"order": 1, "robust": True, "iters": 2}),
    "Line leveling": ("line", {"method": "median", "fit": "offset"}),
    "Histogram flatten": ("histogram", {"low": 1, "high": 99}),
    "Polynomial flatten": ("polynomial", {"order": 2}),
    "Advanced flatten": ("advanced_flatten", {}),
    "Median filter": ("median", {"size": 3}),
    "Despike outliers": ("despike", {"k_sigma": 3.0, "neigh": 3}),
    "Smooth filter": ("smooth", {
        "method": "Gaussian smooth",
        "sigma": 1.0,
        "size": 3, 
        "polyorder": 2
    }),
    "FFT clean": ("fft_clean", {}),
}
TEMPLATE_OPERATIONS.update({
    "Set grayscale Z max": ("zmax", {}),
    "Robust plane leveling (current settings)": ("plane_current", {}),
    "Despike (current settings)": ("despike_current", {}),
    "Smooth (current settings)": ("smooth_current", {}),
    "Detect objects (MaskEditor)": ("detect_objects", {}),
})


def apply_template(stack, template, current, advanced_flatten, segment_frame, fft_clean, set_status):
    """Apply the template operations to `stack` in order.

    `current` holds the panel values used by the '... (current settings)' style operations and by
    'despike'/'smooth' (which ignore their saved parameters, bug B19); 'despike_current' and
    'smooth_current' have no branch (bug B18). Status texts go through `set_status`.
    """
    for op, params in template:
        if op == "plane":
            stack = np.array([plane_fit_subtract(f, **params) for f in stack])
        elif op == "line":
            stack = np.array([line_level(f, **params) for f in stack])
        elif op == "advanced_flatten":
            stack = np.array([advanced_flatten(frame, segment_frame(frame)) for frame in stack])
            set_status("Advanced flatten applied.")

        elif op == "median":
            stack = np.array([median_filter(f, **params) for f in stack])
        elif op == "despike":
            sigma = float(current["despike_sigma"])
            neigh = int(current["despike_neighborhood"])

            stack = np.array([
                despike_outliers(f, k_sigma=sigma, neigh=neigh)[0]
                for f in stack
            ])
        elif op == "smooth":
            method = current["smooth_method"]
            sigma = current["smooth_sigma"]
            size = current["smooth_size"]
            order = current["smooth_order"]

            stack = np.array([
                smooth_filter(f, method, sigma=sigma, size=size, polyorder=order)
                for f in stack
            ])
        elif op == "histogram":
            low = params["low"]
            high = params["high"]
            stack = np.array([
                np.clip(f, np.percentile(f, low), np.percentile(f, high))
                for f in stack
            ])

        elif op == "polynomial":
            order = params.get("order", 2)
            stack = np.array([polynomial_flatten(f, order=order) for f in stack])
        elif op == "zmax":
            # Apply current grayscale Z max to all frames
            try:
                zmax = float(current["zmax_text"])
            except ValueError:
                set_status("Invalid Z max value.")
                continue

            stack = np.array([
                np.clip(f, np.nanmin(f), zmax)
                for f in stack
            ])
        elif op == "plane_current":
            order = current["plane_order"]
            iters = current["plane_iterations"]

            stack = np.array([
                plane_fit_subtract(f, order=order, robust=True, iters=iters)
                for f in stack
            ])

        elif op == "detect_objects":
            # Masks are computed per frame from the detection settings when needed
            set_status("Object detection uses the current detection settings.")

        elif op == "fft_clean":
            stack = np.array([fft_clean(frame, segment_frame(frame)) for frame in stack])
            set_status("FFT artifact removal applied.")



    return stack


def write_template(path, template):
    with open(path, "w") as fh:
        json.dump(template, fh, indent=2)


def read_template(path):
    with open(path, "r") as fh:
        template = json.load(fh)
    return template
