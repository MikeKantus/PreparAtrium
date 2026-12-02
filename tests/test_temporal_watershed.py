import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from scipy import ndimage as ndi
from skimage.draw import disk
from PySide6.QtWidgets import QApplication

from preparatrium.core.processing.segmentation import temporal_watershed
from preparatrium.gui.movitrack.mask_editor import MaskEditorDialog
from preparatrium.gui.polymers.polymer_tracker_dialog import PolymerTrackerDialog


def objects(joined=False, shift=0):
    mask = np.zeros((64, 64), dtype=bool)
    for x in (20, 42):
        rr, cc = disk((30, x + shift), 8, shape=mask.shape)
        mask[rr, cc] = True
    if joined:
        mask[28:33, 25 + shift:38 + shift] = True
    return mask


def count(mask):
    return ndi.label(mask, structure=np.ones((3, 3)))[1]


def test_previous_separate_objects_split_and_stay_split():
    first = objects()
    touching = objects(True, shift=1)
    result, info = temporal_watershed(touching, first, motion_radius=3)
    assert count(first) == 2
    assert count(touching) == 1
    assert count(result) == 2
    assert np.all(~result | touching)
    assert info == {"split_components": 1, "fallback_components": 0}
    later, stats = temporal_watershed(touching, result, motion_radius=3)
    assert count(later) == 2
    assert stats["fallback_components"] == 0


def test_previous_joined_object_is_not_split():
    touching = objects(True)
    result, info = temporal_watershed(touching, touching)
    np.testing.assert_array_equal(result, touching)
    assert info == {"split_components": 0, "fallback_components": 0}


def test_no_history_uses_peaks_and_validates_input():
    touching = objects(True)
    result, info = temporal_watershed(touching, peak_distance=8)
    assert count(result) == 2
    assert info == {"split_components": 1, "fallback_components": 1}
    with pytest.raises(ValueError):
        temporal_watershed(touching, np.zeros((2, 2)))
    with pytest.raises(ValueError):
        temporal_watershed(touching, peak_distance=0)


def test_editor_all_frames_opt_in_and_keep_edited(monkeypatch):
    app = QApplication.instance() or QApplication([])
    first = objects()
    touching = objects(True)
    masks = np.stack([first, touching, touching])
    window = MaskEditorDialog(masks.astype(np.float32), mask=masks)
    window.check_live.setChecked(False)
    monkeypatch.setattr("preparatrium.gui.movitrack.editor_segmentation.segment_frame",
                        lambda image, params: (image.astype(bool), {
                            "image": image, "high": 0, "low": None,
                            "upper": None, "offset_sd": 0, "upper_q": None}))
    window.check_adapt.setChecked(False)
    window._segment_all()
    assert count(window.masks[1]) == 1
    window.check_watershed.setChecked(True)
    window.edited.add(0)
    window._segment_all()
    np.testing.assert_array_equal(window.masks[0], first)
    assert count(window.masks[1]) == 2
    assert count(window.masks[2]) == 2
    assert "watershed:" in window.status_label.text()
    window._undo_mask()
    np.testing.assert_array_equal(window.masks, masks)
    window.close()
    app.processEvents()


def test_editor_current_frame_uses_previous_mask(monkeypatch):
    app = QApplication.instance() or QApplication([])
    masks = np.stack([objects(), objects(True)])
    window = MaskEditorDialog(masks.astype(np.float32), mask=masks)
    window.check_live.setChecked(False)
    monkeypatch.setattr("preparatrium.gui.movitrack.editor_segmentation.segment_frame",
                        lambda image, params: (image.astype(bool), {
                            "image": image, "high": 0, "low": None, "upper": None}))
    window.slider.setValue(1)
    window.check_watershed.setChecked(True)
    window._segment_current()
    assert count(window.masks[1]) == 2
    np.testing.assert_array_equal(window.masks[0], masks[0])
    window.close()
    app.processEvents()


def test_particle_tracker_propagates_first_frame_separation():
    app = QApplication.instance() or QApplication([])
    masks = np.stack([objects(), objects(True, shift=1)])
    dialog = PolymerTrackerDialog(
        masks.astype(np.uint8), masks.astype(np.float32), masks,
        preserve_seed_separation=True)

    assert count(dialog.masks[0]) == 2
    assert count(dialog.masks[1]) == 2
    assert dialog.btn_edit_masks.text() == "Paint / erase first-frame mask..."
    dialog.close()
    app.processEvents()
