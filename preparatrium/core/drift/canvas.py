"""Canvas, padding and crop helpers for aligned stacks; mask propagation.

Moved unchanged from preparatrium.core.drift_tools during the reorganization.
"""
import numpy as np
import cv2
from scipy.ndimage import shift as nd_shift


def align_with_auto_canvas(frames, drifts):
    H, W = frames[0].shape
    H_pad, W_pad, top, left = compute_optimal_canvas(frames, drifts)

    aligned = []
    masks = []

    for i, f in enumerate(frames):
        dy, dx = drifts[i]

        canvas = np.zeros((H_pad, W_pad), dtype=f.dtype)
        mask = np.zeros((H_pad, W_pad), dtype=np.uint8)

        # Base position of the frame without drift.
        y0 = top
        x0 = left

        # Insert the frame.
        canvas[y0:y0+H, x0:x0+W] = f
        mask[y0:y0+H, x0:x0+W] = 1

        # The measured drift is the motion of the current frame relative to
        # the reference, so alignment applies its inverse.
        inverse_shift = (-dy, -dx)
        aligned.append(nd_shift(canvas, shift=inverse_shift, mode="constant", cval=0,
                    order=1, prefilter=False))
        masks.append(nd_shift(mask, shift=inverse_shift, mode="constant", cval=0,
                      order=0, prefilter=False).astype(np.uint8))

    return np.array(aligned), np.array(masks)


def _largest_true_rectangle(valid):
    """Return (y0, y1, x0, x1), end-exclusive, of the largest all-True rectangle."""
    H, W = valid.shape
    heights = np.zeros(W, dtype=int)
    best = (0, 0, 0, 0, 0)  # area, y0, y1, x0, x1
    for y in range(H):
        heights = np.where(valid[y], heights + 1, 0)
        stack = []
        for x in range(W + 1):
            cur = heights[x] if x < W else 0
            start = x
            while stack and stack[-1][1] >= cur:
                s, h = stack.pop()
                area = h * (x - s)
                if area > best[0]:
                    best = (area, y - h + 1, y + 1, s, x)
                start = s
            stack.append((start, cur))
    return best[1:]


def crop_to_union_area(aligned, masks):
    """
    Trim the alignment padding to the smallest rectangle containing every pixel that is
    valid in at least one frame, so no real pixel is lost. The remaining padding stays
    black and is described by the returned masks (usable as an alpha channel).
    """
    aligned = np.asarray(aligned)
    masks = np.asarray(masks)
    union = np.any(masks > 0, axis=0)
    if not union.any():
        raise ValueError("Masks do not contain any valid video pixels")
    ys, xs = np.where(union)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return aligned[:, y0:y1, x0:x1], masks[:, y0:y1, x0:x1]


def crop_to_used_area(aligned, masks, margin=1):
    """
    Remove the padding introduced by alignment, keeping only the largest
    rectangle that is valid in every frame (no black borders in any frame).
    `margin` extra pixels are trimmed around invalid areas to drop edge pixels
    blended by sub-pixel interpolation; use margin=0 to make re-cropping a no-op.
    Falls back to the union of valid pixels if no common area exists.
    """
    aligned = np.asarray(aligned)
    masks = np.asarray(masks)
    valid_all = masks > 0
    union = np.any(valid_all, axis=0)
    if not union.any():
        raise ValueError("Masks do not contain any valid video pixels")

    common = np.all(valid_all, axis=0)
    if margin > 0 and common.any():
        k = 2 * margin + 1
        common = cv2.erode(common.astype(np.uint8), np.ones((k, k), np.uint8)) > 0

    if common.any():
        ys, xs = np.where(common)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        if not common[y0:y1, x0:x1].all():
            y0, y1, x0, x1 = _largest_true_rectangle(common)
    else:
        ys, xs = np.where(union)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1

    return aligned[:, y0:y1, x0:x1], masks[:, y0:y1, x0:x1]


# ============================================================
#                   MASK PROPAGATION
# ============================================================

def propagate_mask(mask0, drifts, ecc_transforms=None, H_pad=None, W_pad=None):
    propagated = []

    H, W = mask0.shape

    if H_pad is not None and W_pad is not None:
        y0 = (H_pad - H) // 2
        x0 = (W_pad - W) // 2

    for i in range(len(drifts)):
        dy, dx = drifts[i]

        if H_pad is not None:
            mask_canvas = np.zeros((H_pad, W_pad), dtype=np.uint8)
            mask_canvas[y0:y0+H, x0:x0+W] = mask0
        else:
            mask_canvas = mask0.copy()

        mask_shifted = nd_shift(mask_canvas, shift=(dy, dx), mode="constant", cval=0)

        if ecc_transforms is not None:
            warp = ecc_transforms[i]
            mask_shifted = cv2.warpAffine(
                mask_shifted.astype(np.uint8),
                warp,
                (mask_shifted.shape[1], mask_shifted.shape[0]),
                flags=cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0
            )

        propagated.append(mask_shifted)

    return np.array(propagated)


# ============================================================
#                   ECC FIRST (WITH PADDING)
# ============================================================

def compute_optimal_canvas(frames, drifts):
    """
    Calculate the smallest canvas containing all translated frames.
    This removes unused padding and keeps only what is required.
    """
    frames = np.asarray(frames)
    drifts = np.asarray(drifts, dtype=float)
    if frames.ndim != 3 or frames.shape[0] == 0:
        raise ValueError("Frames must be a non-empty grayscale stack")
    if drifts.shape != (len(frames), 2) or not np.isfinite(drifts).all():
        raise ValueError("Drifts must contain one finite (dy, dx) pair per frame")

    H, W = frames.shape[1:]

    dy = drifts[:, 0]
    dx = drifts[:, 1]

    # Alignment applies -drift. Round outward so sub-pixel shifts cannot clip
    # an edge, then crop the union of valid masks after alignment.
    top = int(np.ceil(max(0.0, dy.max())))
    bottom = int(np.ceil(max(0.0, -dy.min())))
    left = int(np.ceil(max(0.0, dx.max())))
    right = int(np.ceil(max(0.0, -dx.min())))

    H_pad = H + top + bottom
    W_pad = W + left + right

    return H_pad, W_pad, top, left
