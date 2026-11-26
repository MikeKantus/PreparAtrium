# B01: Optical-flow drift result is rescaled to 0–255, losing heights in nm

**Severity:** Low
**Area:** drift
**Labels:** bug, drift, low
**Status:** Open, not fixed (found during reorganization, 2026-11-26)
**Where (original code, `main` at 12493ee):** `gui/drift_panel.py`, `DriftWindow.finish_optical_flow`, lines 1107–1179 (normalization at 1136–1148)
**Now:** `preparatrium/gui/drift/drift_optical_flow.py` `OpticalFlowMixin.finish_optical_flow`

## What happens
After the optical-flow drift worker finishes, `finish_optical_flow` converts the aligned frames to `uint8` by min/max scaling over the whole stack. The physical height values (nm) are replaced by display intensities 0–255.

The optical-flow method currently has **no button** in the drift panel, so this code is unreachable; it is kept here so it is not lost when the method is re-enabled. Saved AVI videos are 8-bit display images by design (their JSON records `source_intensity_min/max`).

## Steps to reproduce
1. Call `DriftWindow.finish_optical_flow(aligned, masks, drifts)` with a float stack in nm.
2. Inspect `drift_frames`.

## Expected
`drift_frames` keeps the float heights in nm (same as ECC/template matching).

## Actual
`drift_frames.dtype == uint8`, values 0–255.

## Effect on results
Would change every downstream height measurement if the method is re-enabled. No effect today (dead code).

## Notes
Characterized in `tests/test_baseline.py::test_drift_optical_flow_finish`. Status changed since the earlier review: the optical-flow button was removed.
