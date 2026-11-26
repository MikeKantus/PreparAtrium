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

