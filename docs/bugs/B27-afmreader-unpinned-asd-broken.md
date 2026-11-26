# B27: Raw .asd files cannot be opened with AFMReader 0.0.8 (requirements are unpinned)

**Severity:** High
**Area:** setup
**Labels:** bug, setup, high
**Status:** Open; mitigated by pinning AFMReader==0.0.7 in the requirements (found during reorganization, 2026-11-26)
**Where (original code, `main` at 12493ee):** `Requirements.txt` (`AFMReader` without version); `gui/afm_loader.py` `_load_and_cache_asd` (lines 171–174) and `_read_file_to_frames` (lines 1983–1987) use `result[0]`, `result[2]`
**Now:** `requirements.txt` (`AFMReader==0.0.7`, pinned in step 3.1); `preparatrium/core/io/asd.py` `load_and_cache_asd` (was `_load_and_cache_asd`); `preparatrium/gui/loader/metadata_panel.py` `MetadataPanelMixin._read_file_to_frames`

## What happens
AFMReader 0.0.8 changed `load_asd` to return an `AFMScan` object instead of the tuple `(frames, pixel_size, header)`. A fresh `pip install` gets 0.0.8, so every raw `.asd` conversion fails. Folders work only if their TIFF cache was created earlier with AFMReader 0.0.7.

## Steps to reproduce
1. Fresh environment: `pip install -r Requirements.txt` (installs AFMReader 0.0.8).
2. Open a folder that contains only an `.asd` file.

## Expected
The ASD file is converted to `_frameNNNN.tif` + `.json`.

## Actual
`TypeError: 'AFMScan' object is not subscriptable` (afm_loader.py line 174).

## Effect on results
Usability (ASD data cannot be opened); results depend on the installed library version.

## Notes
Verified: with AFMReader 0.0.7, converting `examples/asd/2026-03-110132.asd` reproduces the committed cache exactly (all 1000 frames and the JSON), so 0.0.7 is what produced the example caches. playNano 0.5.3 accepts `>=0.0.7,<0.0.9`. During the reorganization the requirement is pinned to `AFMReader==0.0.7` (no code change). The real fix (support the new return type) is left for later.
