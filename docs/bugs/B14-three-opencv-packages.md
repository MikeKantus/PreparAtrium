# B14: Requirements install three OpenCV packages into the same cv2 folder

**Severity:** Low
**Area:** setup
**Labels:** bug, setup, low
**Status:** Open, not fixed (found during reorganization, 2026-11-26)
**Where:** `Requirements.txt` (`opencv-python`, `opencv-contrib-python`); playNano depends on `opencv-python-headless`

## What happens
All three wheels write the same `cv2` package; which one is active depends on install order.

## Steps to reproduce
1. `pip install -r Requirements.txt`
2. `pip freeze | grep opencv` shows three packages.

## Expected
Exactly one OpenCV package.

## Actual
Three, overwriting each other.

## Effect on results
Possible different OpenCV builds between machines.

## Notes
Allowed to fix in this round: keep only `opencv-python-headless` (required by playNano anyway; the app uses no GUI or contrib functions of OpenCV).
