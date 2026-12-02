# B29: Test run occasionally ends with a segmentation fault (Qt teardown), also on the original code

**Severity:** Low
**Area:** setup
**Labels:** bug, setup, low
**Status:** Open, not fixed (found during reorganization, 2026-11-26)
**Where:** whole test session (`pytest tests`); most likely Qt widgets/threads destroyed in the wrong order when the interpreter exits
**Now:** test harness; mitigation in `tests/conftest.py` `_release_gui_objects`

## What happens
Every so often, a full test run prints `Fatal Python error: Segmentation fault`, sometimes after all the tests
have passed and sometimes partway through. Repeating the same run on the same code usually passes cleanly.

## Steps to reproduce
1. `python -m pytest tests --deselect tests/test_baseline.py::test_load_stp_finishes`
2. Repeat it several times. In 6 full runs during step 3.8 (3 on the new code, 3 on the code before the step),
   one run on each side crashed.

## Expected
The test session always exits cleanly.

## Actual
The process sometimes aborts with a segmentation fault inside Qt or PySide6.

## Effect on results
None on saved data. The crash is in teardown/GUI objects, and every test that ran had passed. In the app,
the same cause could make the program crash when windows are closed (not observed so far).

## Notes
Possible causes: QThreads still running at exit (compare B25, where the thread-stopping `closeEvent` is never
used), matplotlib Qt windows, or widgets that have no parent. It happens on the original code too, so the
reorganization did not cause it.

Observed crash locations:
- At interpreter exit, after all tests had passed (steps 3.8 and 3.7 code).
- During garbage collection, inside matplotlib `Figure.tight_layout` called from `MaskEditorDialog._update_bottom`
  (fixture `editor` in `tests/test_movitrack_exports.py`; step 3.10a, which only moved files). The faulthandler
  output says "Garbage-collecting". This suggests that a Qt or matplotlib object from an earlier test is
  collected after its C++ side is gone.
- During garbage collection inside matplotlib in `test_polymer_tracker_run` (step 3.10b).

Test-side mitigation (step 3.10b, `tests/conftest.py` `_release_gui_objects`): after each test, all open
top-level windows are closed and deleted, matplotlib figures are closed and `gc.collect()` runs. With this,
3 out of 3 full runs passed, and the suite also became about 4× faster (55 s instead of 207 s), because windows
left over from earlier tests no longer keep running. The app itself is unchanged, so the underlying problem
(Qt/matplotlib objects collected in the wrong order) is still open for the app.
