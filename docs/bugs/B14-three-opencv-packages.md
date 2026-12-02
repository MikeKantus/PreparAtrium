# B14: Requirements install three OpenCV packages into the same cv2 folder

**Severity:** Low
**Area:** setup
**Labels:** bug, setup, low
**Status:** Fixed in reorganization step 3.1 (commit "Clean up: archive unused code, tidy requirements, no pip install on launch")
**Where (original code, `main` at 12493ee):** `Requirements.txt` (`opencv-python`, `opencv-contrib-python`); playNano depends on `opencv-python-headless`
**Now:** fixed in step 3.1: `requirements.txt` has only `opencv-python-headless`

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
