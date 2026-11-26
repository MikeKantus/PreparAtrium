"""ECC (enhanced correlation coefficient) alignment: global, sequential and final passes.

Moved unchanged from preparatrium.core.drift_tools during the reorganization.
"""
import numpy as np
import cv2


# ============================================================
#                   GAUSSIAN BLUR (recommended)
# ============================================================

def blur_frame(frame, ksize=5):
    return cv2.GaussianBlur(frame.astype(np.float32), (ksize, ksize), 0)


# ============================================================
#                   MULTI-SCALE ECC
# ============================================================

def ecc_multiscale(ref, img, warp_init):
    scales = [0.25, 0.5, 1.0]
    warp = warp_init.copy()

    for s in scales:
        ref_s = cv2.resize(ref, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        img_s = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)

        warp_s = warp.copy()
        warp_s[:,2] *= s

        try:
            cc, warp_s = cv2.findTransformECC(
                ref_s, img_s, warp_s,
                cv2.MOTION_TRANSLATION,
                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6)
            )
        except cv2.error:
            continue

        warp = warp_s.copy()
        warp[:,2] /= s

    return warp


# ============================================================
#                   ECC FIRST PASS — GLOBAL
# ============================================================

def ecc_align_first_global(frames, mask_frames):
    """
    Improved global ECC: align all frames to frame 0.
    """
    H, W = frames[0].shape
    pad = max(H, W)
    H_pad = H + pad
    W_pad = W + pad

    y0 = (H_pad - H) // 2
    x0 = (W_pad - W) // 2

    ref_canvas = np.zeros((H_pad, W_pad), dtype=np.float32)
    ref_canvas[y0:y0+H, x0:x0+W] = blur_frame(frames[0])
    first_image_canvas = np.zeros((H_pad, W_pad), dtype=np.float32)
    first_image_canvas[y0:y0+H, x0:x0+W] = frames[0].astype(np.float32)

    warp_mode = cv2.MOTION_TRANSLATION
    warp_matrix = np.eye(2, 3, dtype=np.float32)

    aligned = [first_image_canvas]
    transforms = [warp_matrix.copy()]
    masks_out = []

    mask0_canvas = np.zeros((H_pad, W_pad), dtype=np.uint8)
    mask0_canvas[y0:y0+H, x0:x0+W] = 1
    masks_out.append(mask0_canvas)

    for i in range(1, len(frames)):
        registration_canvas = np.zeros((H_pad, W_pad), dtype=np.float32)
        registration_canvas[y0:y0+H, x0:x0+W] = blur_frame(frames[i])
        image_canvas = np.zeros((H_pad, W_pad), dtype=np.float32)
        image_canvas[y0:y0+H, x0:x0+W] = frames[i].astype(np.float32)

        warp_new = ecc_multiscale(
            ref_canvas, registration_canvas, np.eye(2, 3, dtype=np.float32)
        )

        aligned_img = cv2.warpAffine(
            image_canvas, warp_new, (W_pad, H_pad),
            flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

        aligned.append(aligned_img)
        transforms.append(warp_new.copy())

        mask_canvas = np.zeros((H_pad, W_pad), dtype=np.uint8)
        mask_canvas[y0:y0+H, x0:x0+W] = 1
        aligned_mask = cv2.warpAffine(
            mask_canvas, warp_new, (W_pad, H_pad),
            flags=cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        masks_out.append(aligned_mask)

    return np.array(aligned), np.array(masks_out), transforms, H_pad, W_pad


# ============================================================
#                   ECC FIRST PASS — SEQUENTIAL
# ============================================================

def ecc_align_first_sequential(frames, mask_frames):
    """
    Sequential ECC: each frame aligned to the previous aligned frame.
    Extremely robust for AFM drift.
    """
    H, W = frames[0].shape
    pad = max(H, W)
    H_pad = H + pad
    W_pad = W + pad

    y0 = (H_pad - H) // 2
    x0 = (W_pad - W) // 2

    ref_canvas = np.zeros((H_pad, W_pad), dtype=np.float32)
    ref_canvas[y0:y0+H, x0:x0+W] = blur_frame(frames[0])

    warp_matrix = np.eye(2, 3, dtype=np.float32)

    first_image_canvas = np.zeros((H_pad, W_pad), dtype=np.float32)
    first_image_canvas[y0:y0+H, x0:x0+W] = frames[0].astype(np.float32)
    aligned = [first_image_canvas]
    transforms = [warp_matrix.copy()]
    masks_out = []

    mask0_canvas = np.zeros((H_pad, W_pad), dtype=np.uint8)
    mask0_canvas[y0:y0+H, x0:x0+W] = 1
    masks_out.append(mask0_canvas)

    for i in range(1, len(frames)):
        registration_canvas = np.zeros((H_pad, W_pad), dtype=np.float32)
        registration_canvas[y0:y0+H, x0:x0+W] = blur_frame(frames[i])
        image_canvas = np.zeros((H_pad, W_pad), dtype=np.float32)
        image_canvas[y0:y0+H, x0:x0+W] = frames[i].astype(np.float32)

        warp_init = transforms[-1].copy()
        warp_new = ecc_multiscale(ref_canvas, registration_canvas, warp_init)

        aligned_img = cv2.warpAffine(
            image_canvas, warp_new, (W_pad, H_pad),
            flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

        aligned.append(aligned_img)
        transforms.append(warp_new.copy())

        mask_canvas = np.zeros((H_pad, W_pad), dtype=np.uint8)
        mask_canvas[y0:y0+H, x0:x0+W] = 1
        aligned_mask = cv2.warpAffine(
            mask_canvas, warp_new, (W_pad, H_pad),
            flags=cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        masks_out.append(aligned_mask)

        ref_canvas = aligned_img.copy()

    return np.array(aligned), np.array(masks_out), transforms, H_pad, W_pad


# ============================================================
#                   ECC FINAL (WITHOUT PADDING)
# ============================================================

def ecc_align_final(frames, mask_frames):
    H_pad, W_pad = frames[0].shape

    ref_canvas = frames[0].astype(np.float32)

    warp_mode = cv2.MOTION_TRANSLATION
    warp_matrix = np.eye(2, 3, dtype=np.float32)

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-6)

    # Sanity check: mask_frames must exist, have the same length, and same frame shape
    if (mask_frames is None or len(mask_frames) != len(frames) or
            getattr(mask_frames[0], 'shape', None) != (H_pad, W_pad)):
        mask_frames = np.ones((len(frames), H_pad, W_pad), dtype=np.uint8)

    first_mask = np.asarray(mask_frames[0], dtype=np.uint8)
    if first_mask.shape != (H_pad, W_pad):
        first_mask = cv2.resize(first_mask, (W_pad, H_pad), interpolation=cv2.INTER_NEAREST)

    aligned = [ref_canvas.copy()]
    masks_out = [first_mask]
    ecc_transforms = [warp_matrix.copy()]

    for i in range(1, len(frames)):
        img = frames[i].astype(np.float32)

        frame_warp = np.eye(2, 3, dtype=np.float32)
        try:
            _, frame_warp = cv2.findTransformECC(
                ref_canvas, img, frame_warp, warp_mode, criteria
            )
        except cv2.error:
            frame_warp = np.eye(2, 3, dtype=np.float32)

        aligned_img = cv2.warpAffine(
            img, frame_warp, (W_pad, H_pad),
            flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

        mask_i = np.asarray(mask_frames[i], dtype=np.uint8)
        if mask_i.shape != (H_pad, W_pad):
            mask_i = cv2.resize(mask_i, (W_pad, H_pad), interpolation=cv2.INTER_NEAREST)

        aligned_mask = cv2.warpAffine(
            mask_i, frame_warp, (W_pad, H_pad),
            flags=cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

        aligned.append(aligned_img)
        masks_out.append(aligned_mask)
        ecc_transforms.append(frame_warp.copy())

    return np.array(aligned), np.array(masks_out), ecc_transforms


def ecc_transforms_to_drifts(ecc_transforms):
    """
    Convert ECC matrices (2x3) into translations (dy, dx).
    """
    drifts = []
    for M in ecc_transforms:
        dy = float(M[1, 2])
        dx = float(M[0, 2])
        drifts.append([dy, dx])
    return np.array(drifts, dtype=float)
