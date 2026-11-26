import numpy as np
from preparatrium.core.drift.model import DriftModel
from preparatrium.core.drift.ecc import ecc_align_first_global, ecc_align_first_sequential
from preparatrium.core.drift.template_matching import (
    template_matching_global,
    template_matching_sequential,
)
from preparatrium.core.drift.canvas import (
    align_with_auto_canvas,
    crop_to_union_area,
    propagate_mask,
)
from preparatrium.core.drift.masks import sample_mask_otsu, clean_mask

class DriftPipeline:
    def __init__(self, stack):
        self.stack = stack

    def run_ecc1_global(self):
        mask0 = clean_mask(sample_mask_otsu(self.stack[0]))
        zero = np.zeros((len(self.stack), 2))
        mask_drift = propagate_mask(mask0, zero)

        return ecc_align_first_global(self.stack, mask_drift)

    def run_ecc1_sequential(self):
        mask0 = clean_mask(sample_mask_otsu(self.stack[0]))
        zero = np.zeros((len(self.stack), 2))
        mask_drift = propagate_mask(mask0, zero)

        return ecc_align_first_sequential(self.stack, mask_drift)

    def run_tm_global(self, ecc1_stack):
        drifts, conf = template_matching_global(ecc1_stack)
        aligned, masks = align_with_auto_canvas(ecc1_stack, drifts)
        aligned, masks = crop_to_union_area(aligned, masks)
        return aligned, masks, drifts, conf

    def run_tm_sequential(self, ecc1_stack):
        drifts, conf = template_matching_sequential(ecc1_stack)
        aligned, masks = align_with_auto_canvas(ecc1_stack, drifts)
        aligned, masks = crop_to_union_area(aligned, masks)
        return aligned, masks, drifts, conf

    def run_particle_tracking(self, drift_stack, points, radii, **kwargs):
        """Fine particle-tracking alignment: the user-selected points (assumed static)
        are tracked and their mean motion corrects the drift. Returns
        (aligned, masks, drifts, confidence)."""
        from preparatrium.core.drift.particle_tracking import particle_drift_alignment
        return particle_drift_alignment(drift_stack, points, radii, **kwargs)


    @staticmethod
    def process_tm_drifts(drifts, confidence):
        model = DriftModel(drifts, confidence)
        return model.interpolate(), model.detect_segments()


def initial_ecc_global(stack):
    """'Align ECC (first pass)' of the drift panel up to (not including) the crop.

    Moved from gui/drift_panel.py DriftWindow.align_initial_ecc (code unchanged).
    Returns (ecc_frames, ecc_masks_raw) on the padded canvas.
    """
    # 1. Mask from first ORIGINAL frame
    mask0 = sample_mask_otsu(stack[0])
    mask0 = clean_mask(mask0)

    # 2. No drift yet → drift is zero
    zero_drifts = np.zeros((len(stack), 2), dtype=float)

    # 3. ECC alignment with mask (MoviTrack pattern)
    ecc_frames, ecc_masks_raw, ecc_transforms, H_pad, W_pad = ecc_align_first_global(
        stack, np.stack([mask0]*len(stack), axis=0)
    )

    # 4. Propagate mask through ECC transforms
    mask_ecc = propagate_mask(
        mask0,
        zero_drifts,
        ecc_transforms,
        H_pad=H_pad,
        W_pad=W_pad
    )

    # The propagated mask is not used further (as in the panel); the raw ECC masks are returned.
    return ecc_frames, ecc_masks_raw
