# B12: Many broad `except Exception:` / bare `except:` blocks hide errors

**Severity:** Low
**Area:** setup
**Labels:** bug, setup, low
**Status:** Open, not fixed (found during reorganization, 2026-11-26)
**Where (original code, `main` at 12493ee):** 77 occurrences; most in `gui/drift_panel.py` (16), `gui/afm_loader.py` (14), `gui/kymo_model.py`, `gui/kymo_controller.py`, `core/afm_filters.py`
**Now:** the same blocks, unchanged, spread over the new files. Most are in `preparatrium/gui/drift/drift_optical_flow.py`, `preparatrium/gui/loader/`, `preparatrium/core/io/jpk.py`, `preparatrium/gui/drift/drift_alignment.py` and `preparatrium/core/kymograph/` (`grep -rn "except Exception\|except:" preparatrium`).

## What happens
Errors are caught and ignored (`pass`) or turned into a status text, so failures such as B10 are invisible.

## Steps to reproduce
1. e.g. trigger B10: nothing is reported.

## Expected
Errors are logged (and shown when relevant).

## Actual
Silent failure.

## Effect on results
Can hide wrong results; makes debugging hard.

## Notes
Will be easier to address after `print` → `logging` (reorganization step 11).
