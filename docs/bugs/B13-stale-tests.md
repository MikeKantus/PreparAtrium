# B13: Old tests reference functions and file names that no longer exist

**Severity:** Low
**Area:** setup
**Labels:** bug, setup, low
**Status:** Open, not fixed (found during reorganization, 2026-11-26)
**Where (original code, `main` at 12493ee):** `tests/test_afm_loader.py` (`_show_frame`, `raw_stack`); `tests/test_afm_video_loading.py` (expects `exported.avi`, code writes `exported_raw.avi` + `exported_with_overlays.avi`); `tests/test_movitrack_exports.py` (expects `_particle_vectors`, code writes `_particle_vectors_3pts`); `tests/test_app.py` (tests the hello-world stub in `src/`)
**Now:** unchanged (tests keep their names; patch targets were updated during the reorganization)

## What happens
8 of 78 existing tests fail on the unchanged code because the tests were not updated with the code.

## Steps to reproduce
1. `pytest tests/test_afm_loader.py tests/test_afm_video_loading.py tests/test_movitrack_exports.py`

## Expected
Tests describe current behaviour.

## Actual
8 failures (AttributeError / wrong file names).

## Effect on results
None on results; the test suite cannot be trusted as-is.

## Notes
Marked xfail with reason B13. README also still describes the `_particle_vectors` name. Related: B21.
