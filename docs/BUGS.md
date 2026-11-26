# Bug list

Bugs found during the reorganization (branch `laura_organize`). None of them were fixed during the reorganization, so results stay identical to the original code; each will be fixed later in its own commit. Exceptions allowed in this round (setup only) are noted in *Status*.

Each file in `docs/bugs/` is written so it can become a GitHub issue body. **No GitHub issues have been created: the bug list is kept here in the repository for now (decision by Laura, 2026-11-26).** If issues are wanted later, one file becomes one issue like this:

```bash
gh issue create --title "<title from the file's first line>" --label bug --body-file docs/bugs/B01-optical-flow-rescales-heights.md
```

Tests that demonstrate a bug are marked `xfail` in `tests/` with the bug ID in the reason.

| ID | Title | Severity | Area | Status | File |
|---|---|---|---|---|---|
| B02 | Kymographs use 1 nm/pixel because the loader never stores pixel_size_nm for JPK data | High | kymograph | Open | [B02-kymograph-pixel-size-fallback.md](bugs/B02-kymograph-pixel-size-fallback.md) |
| B17 | Kymograph time axis uses the JPK line rate as frame rate | High | kymograph | Open | [B17-kymograph-time-axis-line-rate.md](bugs/B17-kymograph-time-axis-line-rate.md) |
| B27 | Raw .asd files cannot be opened with AFMReader 0.0.8 (requirements are unpinned) | High | setup | Open, mitigated (AFMReader pinned, step 3.1) | [B27-afmreader-unpinned-asd-broken.md](bugs/B27-afmreader-unpinned-asd-broken.md) |
| B03 | Opening a single .stp/.spm/.h5/.avi file fails: loader methods are not defined | Medium | loader | Open | [B03-single-file-loaders-missing.md](bugs/B03-single-file-loaders-missing.md) |
| B04 | Each frame's minimum is shifted to 0 nm on load without being recorded in the history | Medium | loader | Open | [B04-zero-shift-not-in-history.md](bugs/B04-zero-shift-not-in-history.md) |
| B08 | Folder conversion checks one randomly chosen file; mixed-format folders can be skipped | Medium | loader | Open | [B08-folder-conversion-random-sample.md](bugs/B08-folder-conversion-random-sample.md) |
| B09 | Kymograph panel opened from the main window crashes without a stack and is never shown | Medium | kymograph | Open | [B09-main-window-kymo-panel.md](bugs/B09-main-window-kymo-panel.md) |
| B16 | Double-click on an unconverted JPK folder shows an empty file list | Medium | loader | Open | [B16-double-click-jpk-folder-empty.md](bugs/B16-double-click-jpk-folder-empty.md) |
| B18 | Template operations 'Despike (current settings)' and 'Smooth (current settings)' are silently ignored | Medium | loader | Open | [B18-template-current-settings-ignored.md](bugs/B18-template-current-settings-ignored.md) |
| B19 | Template 'despike' and 'smooth' steps ignore their saved parameters | Medium | loader | Open | [B19-template-ignores-saved-params.md](bugs/B19-template-ignores-saved-params.md) |
| B21 | Exported videos cannot be reloaded with their metadata (calibration lost) | Medium | export | Open | [B21-exported-video-loses-calibration.md](bugs/B21-exported-video-loses-calibration.md) |
| B24 | A raw JPK folder with images of different sizes cannot be opened | Medium | loader | Open | [B24-jpk-mixed-sizes-crash.md](bugs/B24-jpk-mixed-sizes-crash.md) |
| B26 | Opening a folder with the example .stp file freezes the app | Medium | loader | Open | [B26-stp-loading-hangs.md](bugs/B26-stp-loading-hangs.md) |
| B01 | Optical-flow drift result is rescaled to 0–255, losing heights in nm | Low | drift | Open | [B01-optical-flow-rescales-heights.md](bugs/B01-optical-flow-rescales-heights.md) |
| B07 | 'Mixed sizes' mode allows only one file at a time | Low | loader | Open | [B07-mixed-sizes-single-file.md](bugs/B07-mixed-sizes-single-file.md) |
| B10 | FPS fallback uses an undefined variable frame_time | Low | loader | Open | [B10-frame-time-undefined.md](bugs/B10-frame-time-undefined.md) |
| B11 | manual_pick_profile is defined twice in the kymograph controller | Low | kymograph | Open | [B11-duplicate-manual-pick-profile.md](bugs/B11-duplicate-manual-pick-profile.md) |
| B12 | Many broad `except Exception:` / bare `except:` blocks hide errors | Low | setup | Open | [B12-broad-except-blocks.md](bugs/B12-broad-except-blocks.md) |
| B13 | Old tests reference functions and file names that no longer exist | Low | setup | Open | [B13-stale-tests.md](bugs/B13-stale-tests.md) |
| B14 | Requirements install three OpenCV packages into the same cv2 folder | Low | setup | Fixed (step 3.1) | [B14-three-opencv-packages.md](bugs/B14-three-opencv-packages.md) |
| B15 | pip install runs on every launch | Low | setup | Fixed (step 3.1) | [B15-pip-install-on-launch.md](bugs/B15-pip-install-on-launch.md) |
| B20 | Translate UI text: status messages and the polymer detection dialog are in Spanish | Low | loader, kymograph | Open | [B20-translate-ui-text.md](bugs/B20-translate-ui-text.md) |
| B22 | Loader saves its whole metadata dict to movitrack_settings.json in the current working directory | Low | loader | Open | [B22-settings-file-in-cwd.md](bugs/B22-settings-file-in-cwd.md) |
| B23 | Files with the .tiff extension are not listed or read by the loader | Low | loader | Open | [B23-tiff-extension-ignored.md](bugs/B23-tiff-extension-ignored.md) |
| B25 | AFMLoaderWidget defines closeEvent twice; the thread-stopping version is never used | Low | loader | Open | [B25-duplicate-closeevent-loader.md](bugs/B25-duplicate-closeevent-loader.md) |
| B28 | Mask editor runs a leftover persistence-length fit with undefined variables after every drawn path | Low | movitrack | Open | [B28-finish-path-leftover-fit.md](bugs/B28-finish-path-leftover-fit.md) |
| B29 | Test run occasionally ends with a segmentation fault (Qt teardown), also on the original code | Low | setup | Open | [B29-intermittent-segfault-tests.md](bugs/B29-intermittent-segfault-tests.md) |
| B05 | Drift padding is not removed (ECC doubles frame size; TM crop keeps it; optical flow crops to union) | – | drift | No longer present | No longer present as described: ECC and *Accept preview* crop to the union of valid pixels, template matching uses a minimal canvas; remaining borders are intentional (masks / alpha PNGs). Not applicable with main at 12493ee (2026-11-25). |
| B06 | "Restart editing" crashes (`list_history.clear()` called with an argument) | – | loader | No longer present | No longer present: `clear()` is called without arguments. Not applicable with main at 12493ee (2026-11-25). |
