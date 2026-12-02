# B04: Each frame's minimum is shifted to 0 nm on load without being recorded in the history

**Severity:** Medium
**Area:** loader
**Labels:** bug, loader, medium
**Status:** Open, not fixed (found during reorganization, 2026-11-26)
**Where (original code, `main` at 12493ee):** `gui/afm_loader.py`: `_zero_baseline_per_frame` (105–112) called in `on_list_selection_changed` (line 2319, JPK); per-frame shift again for every non-ASD stack (lines 2416–2423); QI conversion in `_read_file_to_frames` (`frame_nm - nanmin`, ~line 2062)
**Now:** `preparatrium/core/io/stack_loading.py` `zero_baseline_per_frame` (was `_zero_baseline_per_frame`); `preparatrium/gui/loader/file_selection.py` `FileSelectionMixin.on_list_selection_changed`; `preparatrium/gui/loader/metadata_panel.py` `MetadataPanelMixin._read_file_to_frames`

## What happens
On load, every frame of a JPK/QI/TIFF stack is shifted so that its own minimum is 0 nm (ASD: one stack-wide shift). This is a processing step that changes the data, but `processing_history` is reset to `[]` and the shift is not listed, and the per-frame offsets are not stored.

## Steps to reproduce
1. Load any JPK series.
2. Look at *History* and `meta['processing_history']`.

## Expected
The shift (and the removed offsets per frame) appears in the history/metadata, or is optional.

## Actual
History is empty; absolute heights and frame-to-frame offsets are lost silently.

## Effect on results
**Changes measurements** of absolute height and of height changes between frames.

## Notes
Test: `test_zero_shift_recorded_in_history` (xfail). Whether the shift itself is wanted is a scientific decision for Miguel/Laura; this report is only about it being undocumented.
