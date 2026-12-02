# B17: Kymograph time axis uses the JPK line rate as frame rate

**Severity:** High
**Area:** kymograph
**Labels:** bug, kymograph, high
**Status:** Open, not fixed (found during reorganization, 2026-11-26)
**Where (original code, `main` at 12493ee):** `core/kymo_tools.py` `extract_kymograph` line 49 (`frame_rate` before `real_fps`); same pattern in `core/ui_utils.py` `extend_meta_with_stack_info` line 107–108 (`total_time_s`) and `gui/drift_panel.py` `save_fine_aligned_video` lines 1462–1466 (FPS fallback)
**Now:** `preparatrium/core/kymograph/extract.py` `extract_kymograph`; `preparatrium/core/kymograph/model.py` `KymoModel.real_fps`; `preparatrium/core/io/metadata.py` `extend_meta_with_stack_info`; `preparatrium/core/kymograph/model.py` `KymoModel.total_time_s`; `preparatrium/gui/drift/drift_export.py` `DriftExportMixin.save_fine_aligned_video`

## What happens
For JPK data `meta['frame_rate']` is the **line rate** (shown as "Line/s"; `real_fps = frame_rate / y_pixels`). `extract_kymograph` takes `frame_rate` first, so the time between kymograph rows is 1/line_rate instead of 1/fps.

## Steps to reproduce
1. Load the `examples/jpk_series_small/` Exp 005 JPK series (`frame_rate` = line rate, `real_fps` = frame_rate / 150).
2. Extract a kymograph and look at `axis_t_s`.

## Expected
`axis_t_s[1] == 1 / real_fps`.

## Actual
Exp 005 series: `frame_rate` = 150 (lines/s), `real_fps` = 1.0, but `axis_t_s` = [0, 0.00667, 0.0133, …] (1/150 s per frame). With the `examples/jpk_hsafm_1-SP5-5/` metadata: 1/128 s per frame. Time is too short by a factor `y_pixels`.

## Effect on results
**Changes measurements**: kymograph times and all rates (nm/s) are off by a factor of the number of lines per frame.

## Notes
Test: `test_kymograph_time_axis_uses_frame_rate` (xfail). Exact values are in `tests/baseline/kymo_extract_*`. Related: B02, B10.
