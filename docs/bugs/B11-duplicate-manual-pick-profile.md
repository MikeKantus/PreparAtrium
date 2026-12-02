# B11: manual_pick_profile is defined twice in the kymograph controller

**Severity:** Low
**Area:** kymograph
**Labels:** bug, kymograph, low
**Status:** Open, not fixed (found during reorganization, 2026-11-26)
**Where (original code, `main` at 12493ee):** `gui/kymo_controller.py`, `KymoController.manual_pick_profile`, lines 364 and 402
**Now:** `preparatrium/core/kymograph/controller.py` `KymoController.manual_pick_profile`

## What happens
The second definition silently replaces the first; the first is dead code.

## Steps to reproduce
1. Read the class; only the version at line 402 is used.

## Expected
One definition.

## Actual
Two different definitions; it is unclear which behaviour was intended.

## Effect on results
None known; risk of editing the wrong copy.

## Notes
Related: B25.

**MIGUEL:** which of the two versions is the one you meant? Python always uses the second (later) one.
Both are marked with a `# MIGUEL:` comment in `preparatrium/core/kymograph/controller.py`.
