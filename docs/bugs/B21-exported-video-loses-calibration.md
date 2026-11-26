# B21: Exported videos cannot be reloaded with their metadata (calibration lost)

**Severity:** Medium
**Area:** export
**Labels:** bug, export, medium
**Status:** Open, not fixed (found during reorganization, 2026-11-26)
**Where (original code, `main` at 12493ee):** `gui/afm_loader.py` `save_metadata_and_video` (3178–3259) and `load_video` sidecar lookup (~1048); `gui/drift_panel.py` `save_fine_aligned_video` (1400–1565)
**Now:** `preparatrium/gui/loader/save_panel.py` `SavePanelMixin.save_metadata_and_video`; `preparatrium/gui/loader/video_panel.py` `VideoPanelMixin.load_video`; `preparatrium/gui/drift/drift_export.py` `DriftExportMixin.save_fine_aligned_video`

## What happens
Saving as `clip.avi` writes `clip_raw.avi`, `clip_with_overlays.avi` and `clip_metadata.json` (drift panel: `clip.json`). `clip.avi` itself is not written. Loading `clip_raw.avi` looks for `clip_raw_metadata.json` / `clip_raw.json`, finds nothing and falls back to uncalibrated video.

## Steps to reproduce
1. Load data, *Save video* as `clip.avi`.
2. *Load from > Video* → `clip_raw.avi`.

## Expected
Scan range, FPS and channel restored from the saved metadata.

## Actual
Warning "Metadata not found, calibration will not be accurate"; scan range missing.

## Effect on results
Re-loaded videos have no XY calibration (MoviTrack magnitudes in nm are empty).

## Notes
Test: `test_exported_video_reload_keeps_calibration` (xfail). Related: B13.
