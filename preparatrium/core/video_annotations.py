import numpy as np
import cv2


TEXT_SCALES = {"Small": 0.45, "Medium": 0.7, "Large": 1.0}
# Header band height as a fraction of the image height, per text size.
BAND_FRACTIONS = {"Small": 0.05, "Medium": 0.07, "Large": 0.10}
TEXT_COLORS = {
    "White": (255, 255, 255),
    "Black": (0, 0, 0),
    "Yellow": (0, 255, 255),
    "Cyan": (255, 255, 0),
    "Red": (0, 0, 255),
}
COLOR_PALETTES = {
    "Grayscale": None,
    "Viridis": cv2.COLORMAP_VIRIDIS,
    "Plasma": cv2.COLORMAP_PLASMA,
    "Turbo": cv2.COLORMAP_TURBO,
    "Hot": cv2.COLORMAP_HOT,
}


def get_display_range(frame, metadata=None):
    """Return the (low, high) values mapped to black/white by annotate_frame."""
    arr = np.asarray(frame, dtype=float)
    finite = np.isfinite(arr)
    metadata = metadata or {}
    try:
        low = float(metadata.get("z_display_min_nm"))
        high = float(metadata.get("z_display_max_nm"))
        if np.isfinite(low) and np.isfinite(high) and high > low:
            return low, high
    except (TypeError, ValueError):
        pass
    if not finite.any():
        return 0.0, 1.0
    low, high = np.percentile(arr[finite], [0.5, 99.5])
    if high <= low:
        low, high = float(np.min(arr[finite])), float(np.max(arr[finite]))
    if high <= low:
        high = low + 1.0
    return float(low), float(high)


def annotate_frame(frame, index, metadata=None, *, show_timestamp=False,
                   show_frame_number=False, text_size="Medium", text_color="White",
                   show_scale_bar=False, scale_bar_color=None, color_palette="Grayscale",
                   target_size=None, layout_out=None, speed_factor=None, valid_mask=None,
                   show_speed=True):
    """Return a display-normalized BGR frame with optional scientific annotations.

    Annotations are drawn after resampling the image to the output resolution, so
    text and scale bar keep a constant pixel size and stay sharp. `target_size`
    is the (width, height) box the whole output (image plus bands) should fit;
    without it the output keeps the native image resolution. If `layout_out` is a
    dict it receives the image rectangle inside the output (for click mapping).
    """
    arr = np.asarray(frame, dtype=float)
    if arr.ndim != 2:
        raise ValueError("Annotations require a 2D grayscale frame")

    finite = np.isfinite(arr)
    metadata = metadata or {}
    display_min = metadata.get("z_display_min_nm")
    display_max = metadata.get("z_display_max_nm")
    try:
        low = float(display_min)
        high = float(display_max)
        use_global_z_scale = np.isfinite(low) and np.isfinite(high) and high > low
    except (TypeError, ValueError):
        use_global_z_scale = False
    if not use_global_z_scale and finite.any():
        low, high = np.percentile(arr[finite], [0.5, 99.5])
        if high <= low:
            low, high = float(np.min(arr[finite])), float(np.max(arr[finite]))
    elif not use_global_z_scale:
        low, high = 0.0, 1.0
    if high <= low:
        high = low + 1.0

    image = np.nan_to_num(arr, nan=low, posinf=high, neginf=low)
    image = np.clip((image - low) * 255.0 / (high - low), 0, 255).astype(np.uint8)
    palette = COLOR_PALETTES.get(color_palette)
    bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if palette is None else cv2.applyColorMap(image, palette)
    if valid_mask is not None:
        valid = np.asarray(valid_mask, dtype=bool)
        if valid.shape == bgr.shape[:2]:
            bgr[~valid] = 0  # alignment padding is always black, whatever the palette

    color = TEXT_COLORS.get(text_color, TEXT_COLORS["White"])
    scale_color = TEXT_COLORS.get(scale_bar_color, color)
    scale_bar_text_scale = TEXT_SCALES.get(text_size, TEXT_SCALES["Medium"])
    font = cv2.FONT_HERSHEY_SIMPLEX
    native_h, native_w = image.shape

    labels = []
    if show_timestamp:
        fps = metadata.get("real_fps") or metadata.get("real_FPS") or metadata.get("fps") or metadata.get("frame_rate") or 10.0
        try:
            labels.append(f"{index / float(fps):.2f} s")
        except (TypeError, ValueError, ZeroDivisionError):
            pass
    if show_frame_number:
        labels.append(f"Frame {index}")
    if show_speed and speed_factor is not None and abs(float(speed_factor) - 1.0) > 1e-9:
        labels.append(f"Display speed x {float(speed_factor):g}")

    # Scale bar length in nm (native pixels), or None if it cannot be computed
    native_bar_px = max(1, native_w // 5)
    bar_label = None
    if show_scale_bar:
        pixel_size = metadata.get("pixel_size_nm") or metadata.get("pixel_size")
        try:
            if pixel_size is None:
                # Scan range / original pixel count: cropping does not change the pixel size.
                x_pixels = metadata.get("x_pixels") or native_w
                pixel_size = float(metadata["x_range_nm"]) / float(x_pixels)
            bar_length_nm = native_bar_px * float(pixel_size)
            bar_label = f"{bar_length_nm:.3g} nm"
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            bar_label = None

    # Output resolution: fit target_size including the bands, never below native
    band_fraction = BAND_FRACTIONS.get(text_size, BAND_FRACTIONS["Medium"])
    n_bands = (1 if labels else 0) + (1 if bar_label else 0)
    scale = 1.0
    if target_size:
        tw, th = target_size
        scale = min(tw / native_w, th / (native_h * (1 + n_bands * band_fraction)))
        scale = max(scale, 0.05)
    out_w = max(1, int(round(native_w * scale)))
    out_h = max(1, int(round(native_h * scale)))
    if (out_w, out_h) != (native_w, native_h):
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        bgr = cv2.resize(bgr, (out_w, out_h), interpolation=interp)
        if scale > 1:
            bgr = np.clip(bgr, 0, 255)

    margin = max(8, int(round(min(out_h, out_w) * 0.025)))
    _, reference_height = cv2.getTextSize("Hg", font, 1.0, 1)[0]
    band_height = max(14, int(round(out_h * band_fraction)))
    band_text_scale = 0.6 * band_height / max(1, reference_height)
    band_text_thickness = max(1, int(round(band_text_scale * 1.5)))
    scale_bar_thickness = max(1, int(round(scale_bar_text_scale * 2)))
    band_color = (235, 235, 235) if text_color == "Black" else (24, 24, 24)

    bar_px = max(1, int(round(native_bar_px * scale)))
    x_end = out_w - margin
    x_start = x_end - bar_px
    if show_scale_bar:
        y_bar = out_h - margin
        tick = scale_bar_thickness * 2
        cv2.line(bgr, (x_start, y_bar), (x_end, y_bar), scale_color, scale_bar_thickness, cv2.LINE_AA)
        cv2.line(bgr, (x_start, y_bar - tick), (x_start, y_bar + tick), scale_color, scale_bar_thickness, cv2.LINE_AA)
        cv2.line(bgr, (x_end, y_bar - tick), (x_end, y_bar + tick), scale_color, scale_bar_thickness, cv2.LINE_AA)

    parts = []
    if layout_out is not None:
        layout_out.update(
            img_x=0, img_y=band_height if labels else 0, img_w=out_w, img_h=out_h,
            native_w=native_w, native_h=native_h)
    if labels:
        band = np.full((band_height, out_w, 3), band_color, dtype=np.uint8)
        x = margin
        for label in labels:
            (text_width, text_height), _ = cv2.getTextSize(label, font, band_text_scale, band_text_thickness)
            cv2.putText(band, label, (x, (band_height + text_height) // 2), font, band_text_scale,
                        color, band_text_thickness, cv2.LINE_AA)
            x += text_width + 2 * margin
        parts.append(band)
    parts.append(bgr)
    if bar_label:
        footer = np.full((band_height, out_w, 3), band_color, dtype=np.uint8)
        (text_width, text_height), _ = cv2.getTextSize(bar_label, font, band_text_scale, band_text_thickness)
        # Centered under the bar
        tx = max(margin, min(out_w - margin - text_width, (x_start + x_end - text_width) // 2))
        cv2.putText(footer, bar_label, (tx, (band_height + text_height) // 2), font, band_text_scale,
                    scale_color, band_text_thickness, cv2.LINE_AA)
        parts.append(footer)

    return np.vstack(parts) if len(parts) > 1 else bgr
