# B02: Kymographs use 1 nm/pixel because the loader never stores pixel_size_nm for JPK data

**Severity:** High
**Area:** kymograph
**Labels:** bug, kymograph, high
**Status:** Open, not fixed (found during reorganization, 2026-11-26)
**Where (original code, `main` at 12493ee):** `gui/afm_loader.py` `update_metadata_panel` (lines 2176–2182, computes the value only for display); `gui/kymo_model.py` `KymoModel.pixel_size_nm` (lines 146–156, fallback `1.0`); `core/kymo_tools.py` `extract_kymograph` (lines 39–46, fallback `1.0`)
**Now:** `preparatrium/gui/loader/metadata_panel.py` `MetadataPanelMixin.update_metadata_panel`; `preparatrium/core/kymograph/model.py` `KymoModel.pixel_size_nm`; `preparatrium/core/kymograph/extract.py` `extract_kymograph`

## What happens
JPK sidecar JSON files contain `x_range_nm` and `x_pixels` but no `pixel_size_nm`. The loader shows the pixel size in the metadata panel (`x_range / x_pixels`) but never writes it to `meta`. The kymograph model then falls back to 1.0 nm/pixel and only prints a warning.

## Steps to reproduce
1. Open `examples/jpk_series_small/` (Exp 005 JPK series) in the loader and load all frames.
2. Send to drift, then *Open Kymograph Panel*, draw a line and extract a kymograph.

## Expected
Distance axis in nm using 150 nm / 150 px = 1.0 nm/px for this series, and 150 nm / 128 px = 1.17 nm/px for `examples/jpk_hsafm_1-SP5-5/`.

## Actual
Loaded JPK metadata has `pixel_size_nm: None`; the kymograph uses 1.0 nm/px. Correct only by coincidence for Exp 005 (150 nm / 150 px). With the `examples/jpk_hsafm_1-SP5-5/` metadata (150 nm / 128 px = 1.17 nm/px) the kymograph still uses 1.0, so lengths and rates are about 15 % too small.

## Effect on results
**Changes measurements**: kymograph lengths, widths and rates (nm, nm/s).

## Notes
Tests: `test_loader_stores_pixel_size`, `test_kymograph_pixel_size_from_scan_range` (xfail). MoviTrack is not affected (`_pixel_size_nm` uses the scan range). Related: B17.
