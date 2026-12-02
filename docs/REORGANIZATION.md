# Reorganization of PreparAtrium

Branch: `laura_organize`. Goal: same results, clearer structure. Back end (`preparatrium/core/`, no Qt)
does analysis and file I/O; front end (`preparatrium/gui/`) only shows widgets and calls the back end.
No bug is fixed in this work (see [BUGS.md](BUGS.md)); every step is checked against the baseline
tests (`tests/test_baseline.py`, bit-identical outputs).

## Status

| Step | What | Commit |
|---|---|---|
| 0 | Inventory (report in chat) | – |
| 1 | Baseline tests | `1239ac6` |
| – | Bug documentation (B01–B27; B28, B29 added in 3.8) | `7f7ede7` |
| 2 | Proposed structure (below) — approved 2026-11-26 | – |
| 3.1 | Clean up: archive unused code, delete caches, `.gitignore`, requirements split, no pip install | `f8b6c79` |
| 3.2 | Photosynthesis added to `legacy/photosynthesis/` (unchanged) | `b4f23c9` |
| 3.2b | Example data moved to `examples/` | `bf8e6e6` |
| 3.3 | Package skeleton: `core/`, `gui/` → `preparatrium/core/`, `preparatrium/gui/` | `de91627` |
| 3.4 | Existing `core/` modules split into `io/`, `processing/`, `drift/`, `kymograph/`, `movitrack/`, `polymers/` | `2aa64c3` |
| 3.5a | Loader back end, part 1: file reading, metadata, folder conversion → `core/io/` | `33bf7ec` |
| 3.5b | Loader back end, part 2: stack assembly on file selection → `core/io/stack_loading.py` | `cccd442` |
| 3.5c | Loader back end, part 3: filters, templates, grayscale → `core/processing/` | `0d59032` |
| 3.5d | Loader back end, part 4: saving → `core/export/` | `c9b303a` |
| 3.6 | Drift back end → `core/drift/`, `core/export/`, `core/io/video.py` | `2ee8ae0` |
| 3.7 | Kymograph model and controller → `core/kymograph/` | `bf6a99e` |
| 3.8 | MoviTrack back end → `core/movitrack/` (+ B28, B29) | `6475377` |
| 3.9 | Polymer tracker summary → `core/polymers/` | `995ee05` |
| 3.10a | GUI files into `gui/loader`, `drift`, `kymograph`, `movitrack`, `polymers`, `analyticum` | `f899999` |
| 3.10b | `AFMLoaderWidget` split into mixins; test harness releases GUI objects (B29) | `cffe1b7` |
| 3.10c | `DriftWindow` split into mixins | `5591263` |
| 3.10d | `MoviTrackWindow`, `MaskEditorDialog` split into mixins | `a5cf7ec` |
| 3.10e | `MainWindow`, `KymoManager`, `PolymerTrackerDialog` split | `ad602ba` |
| 3.10f | Unused GUI imports removed; bug docs point to new locations | `5bba07f` |
| 3.11a | `print` → `logging` | `4623814` |
| 3.11b | Comments and docstrings translated to English | `8c0f3b9` |
| final | ARCHITECTURE.md, README.md, this file | see git log |

---

## Step 2 proposal: target layout

(The plan that was approved. What was actually built, and where it differs: see the old → new tables and
"Deviations from the step-2 proposal" below, and [ARCHITECTURE.md](ARCHITECTURE.md).)

```
run_preparatrium.py            # entry point only (no pip install)
run_analyticum.py              # second entry point (Analyticum), same rules
requirements.txt               # runtime, one OpenCV package, AFMReader==0.0.7 pinned (B27)
requirements-dev.txt           # pytest, black, flake8
requirements-lock.txt          # exact versions the baseline was recorded with (pip freeze)
Templates/                     # unchanged location: the app saves user templates here
preparatrium/
  core/                        # BACK END - no Qt imports
    io/
      metadata.py              # alias table, resolve/normalize, z-scale json, per-frame json, stack-info extension
      jpk.py                   # JPK TIFF tag parsing (scan, cantilever, feedback)
      jpk_folder.py            # HS-AFM folder preloader (playNano) - was core/preloader_hsafm.py
      jpk_qi.py                # QI height calibration + TIFF/JSON cache
      asd.py                   # ASD load, stack-wide Z offset, TIFF/JSON cache
      spm_stp.py               # STP/SPM conversion to TIFF/JSON
      tiff.py                  # TIFF + sidecar metadata, natural sort, stack building
      video.py                 # AVI/MP4 frame reading (loader + drift), sidecar lookup
      folder_cache.py          # folder conversion dispatch (single click / double click paths, as-is)
      stack_loading.py         # read selected files -> stack + meta (zero shift, Z range, FPS derivation)
    processing/
      plane_level.py  line_level.py  median.py  despike.py  smoothing.py  remove_lines.py
      basic_filters.py         # "Apply filters" loop (playNano plane/line, histogram, polynomial)
      advanced_pipeline.py     # "Advanced filters" loop (plane/line/median/despike/smooth)
      advanced_flatten.py      # masked plane + row model - was core/masked_flatten.py (part)
      fft_clean.py             # masked FFT clean - was core/masked_flatten.py (part)
      segmentation.py          # was core/segmentation_tools.py
      templates.py             # template operations table, apply_template, JSON load/save
      grayscale.py             # Z display range recomputation
      stack_ops.py             # apply_to_stack
    drift/
      masks.py                 # Otsu sample mask + clean (drift versions)
      ecc.py                   # ECC global/sequential/final, transforms -> drifts
      template_matching.py     # template search, global/sequential TM, raw drift
      particle_tracking.py     # was core/particle_drift.py
      canvas.py                # optimal canvas, auto-canvas alignment, crops, mask propagation
      model.py                 # DriftModel
      pipeline.py              # DriftPipeline + the per-button sequences now inside DriftWindow
      optical_flow.py          # crop + 0-255 rescale from finish_optical_flow (B01, unreachable; see Q4)
    kymograph/
      extract.py               # was core/kymo_tools.py
      model.py                 # KymoModel (no Qt; kept as a class, methods unchanged)
      polymer_detection.py     # KymoModel.detect_polymers body + fallbacks, centerline ordering
      panorama.py              # KymoModel.build_panorama body
      controller.py            # KymoController (no Qt; thin class, state unchanged)
      edges.py                 # detect_polymer_edges, template segment selection
      rates.py                 # slope segments, segment fit, disassembly rate, phase classification
      smoothing.py             # kymograph smoothing + brightness/contrast
    movitrack/
      frames.py                # uint8 conversion, Z range from meta, calibration (_pixel_size_nm)
      masks.py                 # Otsu mask + clean (MoviTrack versions, differ from drift ones)
      heatmap.py               # residence map
      vector_field.py          # Farneback flow, motion_vector_grid, per-step averaging
      particle_vectors.py      # was core/particle_vectors.py
      tracking.py              # objects, linking, joining, flow tracers, common drift (msd_tools part)
      msd.py                   # MSD, fit, motion type, analyze (msd_tools part)
      export.py                # CSV rows for heatmap / vectors / particle vectors
    polymers/
      skeleton.py              # centerline masks, cut/join, skeleton graph, branches, detection
      measurements.py          # length, sampling, diameter, cross section
      persistence.py           # persistence length / stats
      object_tracking.py       # polymer_track: component selection, object tracking (part 1)
      segment_motion.py        # polymer_track: segments, displacements, decomposition, MSD (part 2)
    analyticum.py              # unchanged
    session.py                 # session name + default file names (pure part of session_name.py)
    annotations.py             # was core/video_annotations.py (cv2 rendering of frames)
    export/
      video.py                 # AVI writing + export metadata dict (loader + drift save)
      frames.py                # single frame + metadata frame export
  gui/                         # FRONT END - widgets only
    main_window.py
    widgets/   vertical_button.py, wrapped_label.py, qimage.py (frame_to_qimage_safe, numpy_to_qimage),
               file_dialogs.py (QSettings-remembering dialogs from session_name.py)
    styles/    app_theme.py
    assets/    Preparatrium_bg.png, Preparatrium_icon.png
    loader/    loader_panel.py (AFMLoaderWidget: builds UI, wires signals)
               file_browser.py, filters_panel.py, templates_panel.py, preview.py, playback.py,
               metadata_panel.py, video_panel.py, save_panel.py
    drift/     drift_panel.py (DriftWindow), drift_preview.py, drift_export.py, plot_window.py
    kymograph/ kymo_panel.py, kymo_canvas.py, kymo_analyzer.py (matplotlib), kymo_manager.py (matplotlib window, flagged)
    movitrack/ movitrack_window.py, movitrack_exports.py, mask_editor.py (+ split), msd_panel.py, roi_picker.py
    polymers/  polymer_dialog.py, polymer_tracker_dialog.py
    analyticum/analyticum_window.py
legacy/
  README.md
  photosynthesis/              # Laura's Photosynthesis project, unchanged, not imported
archive/                       # everything unused, kept but not imported (see table)
examples/                      # example data, moved from the repository root (see table)
tests/
docs/   ARCHITECTURE.md, REORGANIZATION.md, BUGS.md, bugs/
.github/ISSUE_TEMPLATE/bug_report.md
```

### How the big GUI classes are split (step 10)

`AFMLoaderWidget`, `DriftWindow`, `MoviTrackWindow` and `MaskEditorDialog` are each one QWidget whose
methods share `self.<widget>` attributes. To split them without changing behaviour, each topic becomes a
**mixin class in its own file** (e.g. `FiltersPanelMixin` with the filter methods) and the widget class
inherits from all of them. Method bodies, attribute names and signal wiring stay exactly the same, so
`loader.combo_level`, `loader.apply_filters()` etc. keep working. `__init__` (UI construction, ~800
lines in the loader) is split into `_build_<section>()` methods in the same files, called in the same
order.

### How back-end code leaves the widgets (steps 5-9)

The computation inside a GUI method moves to a plain function in `core/`; the method keeps reading the
widgets and calls the function with the same values, in the same order, with the same dtypes. Example:

```python
# gui/loader/filters_panel.py
def apply_advanced_pipeline(self, base_stack):
    ...
    stack = advanced_pipeline(base_stack, plane=self.chk_plane_level.isChecked(), ...)  # core
    self.processed_stack = stack.astype(np.float32)
```

Where a GUI method mixes computation with status messages and early `return`s (e.g.
`on_list_selection_changed`, `_apply_template`), the core function returns the result plus the message,
and the method shows it - same text, same order. Bugs inside moved code move with it unchanged.

---

## Old -> new table

### Entry points, setup

| Old | New | Notes |
|---|---|---|
| `run_preparatrium.py` | `run_preparatrium.py` | `pip install` + terminal clear removed (B15); imports `preparatrium.gui...` |
| `run_analyticum.py` | `run_analyticum.py` | same |
| `Requirements.txt` | `requirements.txt`, `requirements-dev.txt`, `requirements-lock.txt` | one OpenCV (`opencv-python-headless`, B14), `AFMReader==0.0.7` (B27) |
| `pyproject.toml` | `pyproject.toml` | package `preparatrium` from repo root instead of `src/`; pytest `pythonpath = ["."]` |
| – | `.gitignore` | `__pycache__/`, `.venv/`, `*.pyc`, `.DS_Store`, `movitrack_settings.json` |

### core/

| Old | New | Renames |
|---|---|---|
| `core/afm_filters.py` `plane_fit_subtract`, `_poly_design_matrix` | `core/processing/plane_level.py` | – |
| `core/afm_filters.py` `line_level` | `core/processing/line_level.py` | – |
| `core/afm_filters.py` `smooth_filter` | `core/processing/smoothing.py` | – |
| `core/afm_filters.py` `median_filter` | `core/processing/median.py` | – |
| `core/afm_filters.py` `despike_outliers` | `core/processing/despike.py` | – |
| `core/afm_filters.py` `remove_lines` | `core/processing/remove_lines.py` | – |
| `core/afm_filters.py` `apply_to_stack` | `core/processing/stack_ops.py` | – |
| `core/masked_flatten.py` `ROW_METHODS`, `_mad_sigma`, `_design`, `polynomial_background`, `_fill_nan`, `row_model`, `background_mask`, `masked_flatten` | `core/processing/advanced_flatten.py` | – |
| `core/masked_flatten.py` `masked_fft_clean` | `core/processing/fft_clean.py` | – |
| `core/segmentation_tools.py` | `core/processing/segmentation.py` | – |
| `core/preloader_hsafm.py` | `core/io/jpk_folder.py` | – |
| `core/drift_tools.py` `sample_mask_otsu`, `clean_mask` | `core/drift/masks.py` | – |
| `core/drift_tools.py` `blur_frame`, `ecc_multiscale`, `ecc_align_first_global`, `ecc_align_first_sequential`, `ecc_align_final`, `ecc_transforms_to_drifts` | `core/drift/ecc.py` | – |
| `core/drift_tools.py` `find_best_template`, `match_template_in_window`, `drift_template_matching`, `template_matching_sequential`, `pick_best_reference`, `template_matching_global`, `compute_raw_drift` | `core/drift/template_matching.py` | – |
| `core/drift_tools.py` `align_with_auto_canvas`, `_largest_true_rectangle`, `crop_to_union_area`, `crop_to_used_area`, `propagate_mask`, `compute_optimal_canvas` | `core/drift/canvas.py` | – |
| `core/particle_drift.py` | `core/drift/particle_tracking.py` | – |
| `core/drift_model.py` | `core/drift/model.py` | – |
| `core/drift_pipeline.py` | `core/drift/pipeline.py` | – |
| `core/kymo_tools.py` | `core/kymograph/extract.py` | – |
| `core/msd_tools.py` `BIG`, `make_track`, `extract_objects`, `link_objects`, `join_tracks`, `flow_tracers`, `common_drift` | `core/movitrack/tracking.py` | – |
| `core/msd_tools.py` `track_msd`, `fit_msd`, `motion_type`, `analyze` | `core/movitrack/msd.py` | – |
| `core/particle_vectors.py` | `core/movitrack/particle_vectors.py` | – |
| `core/polymer_tools.py` `draw_centerline_mask`, `cut_mask_along_centerline`, `join_mask_endpoints`, `_skeleton_graph`, `_find_branches`, `detect_polymers_from_skeleton`, `clean_centerline` | `core/polymers/skeleton.py` | – |
| `core/polymer_tools.py` `polyline_length`, `sample_along`, `measure_diameter`, `cross_section` | `core/polymers/measurements.py` | – |
| `core/polymer_tools.py` `_resample_physical`, `_fit_persistence`, `persistence_stats`, `persistence_length` | `core/polymers/persistence.py` | – |
| `core/polymer_track.py` `select_component`, `_gap_runs`, `track_selected_object`, `centerline_of` | `core/polymers/object_tracking.py` | – |
| `core/polymer_track.py` `split_centerline`, `segment_masks`, `track_segments`, `segment_displacements`, `_fit_similarity`, `motion_decomposition`, `segment_msd`, `quiver_vectors`, `analyze_selected_polymer` | `core/polymers/segment_motion.py` | – |
| `core/analyticum.py` | `core/analyticum.py` | – |
| `core/video_annotations.py` | `core/annotations.py` | – |
| `core/session_name.py` `get_session_name`, `set_session_name`, `name_from_path`, `default_filename` | `core/session.py` | – |
| `core/session_name.py` `_settings`, `last_dir`, `remember_dir`, `*_dialog` (Qt) | `gui/widgets/file_dialogs.py` | – |
| `core/ui_utils.py` `WrappedLabel` (Qt) | `gui/widgets/wrapped_label.py` | – |
| `core/ui_utils.py` `frame_to_qimage_safe` (Qt) | `gui/widgets/qimage.py` | – |
| `core/ui_utils.py` `extend_meta_with_stack_info` | `core/io/metadata.py` | – |

Old module paths (`core.afm_filters`, …) are **not** kept as compatibility shims; every import is
updated.

> **MIGUEL:** if you have scripts outside this repository that import the old paths (`core.afm_filters`,
> `gui.afm_loader`, `core.polymer_tools`, …), they will fail with `ModuleNotFoundError`. Change their imports
> using the tables in this section, or tell Laura and small forwarding modules can be added.

### Back end extracted from gui/afm_loader.py (steps 3.5a–d, as built)

| Old (`gui/afm_loader.py`) | New | Renames |
|---|---|---|
| `_natural_path_key` | `core/io/tiff.py` | `natural_path_key` |
| `load_tiff_with_metadata` | `core/io/tiff.py` `load_tiff_with_metadata(tiff_path, read_metadata)` | method kept as wrapper |
| `_read_metadata_jpk` | `core/io/jpk.py` `read_metadata_jpk(path)` | method kept as wrapper |
| `meta_aliases` (in `__init__`), `resolve_meta_value` | `core/io/metadata.py` `META_ALIASES`, `resolve_meta_value(meta, key, alias_table)` | method kept as wrapper |
| `_persist_z_scale_metadata` | `core/io/metadata.py` | `persist_z_scale_metadata` |
| `_zero_asd_z_offset`, `_find_asd_cache`, `_read_asd_cache`, `_load_and_cache_asd`; ASD loop of `preview_folder_contents` | `core/io/asd.py` (+ `convert_asd_folder`) | leading `_` dropped |
| QI block of `_read_file_to_frames`; QI loop of `preview_folder_contents` | `core/io/jpk_qi.py` `read_qi_file`, `convert_qi_folder` | new functions |
| STP loop of `preview_folder_contents` | `core/io/spm_stp.py` `convert_stp_folder` | new function |
| `_zero_baseline_per_frame`, `_read_file_to_frames` (incl. the calls to undefined methods, B03) | `core/io/stack_loading.py` `zero_baseline_per_frame`, `read_file_to_frames(p, read_metadata)` | method kept as wrapper |
| `_preprocess_folder_if_needed` (incl. `random.choice`, B08) | `core/io/folder_cache.py` `preprocess_folder_if_needed(folder, read_file_to_frames)` | method kept as wrapper |
| stack assembly in `on_list_selection_changed` (incl. B04, B10) | `core/io/stack_loading.py` `prepare_file_frames`, `combine_frames`, `derive_real_fps`, `normalize_z`, `z_range_metadata` | new functions |
| sidecar / frames / calibration / metadata in `load_video` | `core/io/video.py` `find_video_sidecar`, `read_video_sidecar`, `read_video_frames`, `parse_video_calibration`, `build_video_meta` | new functions |
| frame loop of `apply_filters` | `core/processing/basic_filters.py` `apply_basic_filters` | – |
| `line_options` + frame loop of `apply_advanced_pipeline` | `core/processing/advanced_pipeline.py` `LINE_OPTIONS`, `apply_advanced_pipeline` | – |
| percentile clip of `on_histogram_slider_changed` | `core/processing/histogram.py` `histogram_clip_stack` | – |
| frame loop of `_apply_remove_lines` | `core/processing/remove_lines.py` `remove_lines_in_frames` | – |
| `template_operations`, `_apply_template` loop (B18/B19), template JSON | `core/processing/templates.py` `TEMPLATE_OPERATIONS`, `apply_template`, `write_template`, `read_template` | – |
| statistics of `_recompute_grayscale_max` | `core/processing/grayscale.py` `grayscale_metadata` | – |
| JSON / AVI writing of `save_metadata_and_video`; `save_frame_and_metadata` | `core/export/video.py` `write_metadata_json`, `write_avi`; `core/export/frames.py` `write_frame_image`, `frame_metadata`, `write_frame_metadata` | – |
| `numpy_to_qimage` (Qt) | `gui/widgets/qimage.py` | – |
| never called: `normalize_meta_with_aliases`, `_is_metadata_frame`, `_parse_metadata_frame`, `build_stack_from_tiffs`, `update_metadata_json`, `_make_metadata_frame`, `_make_thumbnail`, `_after_basic_filters`, `_on_processing_finished`, `populate_list` | `archive/unused/gui/afm_loader_unused_methods.py` | – |

### Back end extracted from other GUI files (steps 3.6–3.9, as built)

| Old | New |
|---|---|
| `gui/drift_panel.py` `read_avi_frames` | `core/io/video.py` |
| `gui/drift_panel.py` `numpy_to_qimage` | `gui/widgets/qimage.py` `numpy_to_qimage_copy` |
| `gui/drift_panel.py` mask + ECC + propagation in `align_initial_ecc` | `core/drift/pipeline.py` `initial_ecc_global` |
| `gui/drift_panel.py` crop + rescale in `finish_optical_flow` (B01) | `core/drift/optical_flow.py` `crop_to_mask_union`, `rescale_to_uint8` |
| `gui/drift_panel.py` display scaling in `_raw_frame` | `core/export/render.py` `display_uint8` |
| `gui/drift_panel.py` XVID writers, export JSON, `_json_default`, alpha PNG | `core/export/video.py` `open_xvid_writer`, `write_export_metadata`, `json_default`, `write_alpha_png` |
| `gui/kymo_model.py` (no Qt) | `core/kymograph/model.py` (`KymoModel`), `polymer_detection.py` (`detect_polymers`, fallbacks, centerline ordering) |
| `gui/kymo_controller.py` (no Qt) | `core/kymograph/controller.py` (`KymoController`), `edges.py`, `rates.py`, `smoothing.py` (`brightness_contrast`) |
| `gui/movitrack_window.py` `_to_uint8`, `_meta_z_range`, `_skeleton_params_from_meta`, `_pixel_size_nm`; mask editor `_display_range` | `core/movitrack/frames.py` `to_uint8`, `meta_z_range`, `skeleton_params_from_meta`, `pixel_size_nm`, `display_range` |
| `gui/movitrack_window.py` `sample_mask_otsu`, `clean_mask` | `core/movitrack/masks.py` |
| `gui/movitrack_window.py` `motion_vector_grid`, `_farneback`, step averaging, vector table, mask labels | `core/movitrack/vector_field.py` |
| `gui/movitrack_window.py` residence map, `_panorama` | `core/movitrack/heatmap.py` `residence_map`, `panorama` |
| CSV / `.npz` / AVI writing of MoviTrack window, mask editor, MSD panel, polymer tracker | `core/movitrack/export.py` |
| mask editor item measurement | `core/polymers/measurements.py` `measure_item` |
| `gui/polymer_tracker_dialog.py` `_get_component_by_label`; `_pixel_size_nm` (identical copy, merged) | `core/polymers/object_tracking.py` `get_component_by_label`; `core/movitrack/frames.py` `pixel_size_nm` |
| mean step in `PolymerTrackerDialog.run` | `core/polymers/segment_motion.py` `mean_translation_step` |

### GUI files (steps 3.10a–f, as built)

| Old | New |
|---|---|
| `gui/main_window.py` `MainWindow` | `gui/main_window.py` + `gui/panel_switching.py` (`PanelSwitchingMixin`) |
| `gui/main_window.py` `VerticalButton` | `gui/widgets/vertical_button.py` |
| `gui/afm_loader.py` `AFMLoaderWidget` (+ alias `AFMLoaderWindow`) | `gui/loader/loader_panel.py` + mixins `file_browser.py`, `file_selection.py`, `metadata_panel.py`, `video_panel.py`, `filters_panel.py`, `advanced_tools.py`, `preview.py`, `playback.py`, `save_panel.py`, `templates_panel.py` |
| `gui/drift_panel.py` `DriftWindow` | `gui/drift/drift_panel.py` + mixins `drift_loading.py`, `drift_preview.py`, `drift_trim.py`, `drift_alignment.py`, `drift_optical_flow.py`, `drift_particles.py`, `drift_layout.py`, `drift_export.py` |
| `gui/drift_panel.py` `PlotWindow` | `gui/drift/plot_window.py` |
| `gui/kymo_panel.py`, `gui/kymo_canvas.py`, `gui/kymo_analyzer.py` | `gui/kymograph/` (same names; `kymo_analyzer` draws with matplotlib) |
| `gui/kymo_manager.py` `KymoManager` (matplotlib window, flagged, left as is) | `gui/kymograph/kymo_manager.py` + `kymo_manager_controls.py`, `kymo_manager_lists.py` |
| `gui/movitrack_window.py` `MoviTrackWindow` | `gui/movitrack/movitrack_window.py` + mixins `masks_panel.py`, `video_area.py`, `heatmap_panel.py`, `vectors_panel.py`, `vector_export.py` |
| `gui/movitrack_window.py` constants, `_new_figure`, `_particle_skeleton_figure` | `gui/movitrack/constants.py`, `gui/movitrack/figures.py` |
| `gui/movitrack_mask_editor.py` `MaskEditorDialog` | `gui/movitrack/mask_editor.py` + mixins `editor_frames.py`, `editor_segmentation.py`, `editor_polymers.py`, `editor_drawing.py`, `editor_results.py`, `editor_layout.py`; constants in `editor_constants.py` |
| `gui/movitrack_mask_editor.py` `RoiPickerDialog` | `gui/movitrack/roi_picker.py` |
| `gui/movitrack_msd_panel.py` | `gui/movitrack/msd_panel.py` |
| `gui/polymer_dialog.py` | `gui/polymers/polymer_dialog.py` |
| `gui/polymer_tracker_dialog.py` | `gui/polymers/polymer_tracker_dialog.py` + `tracker_view.py` (mixin), `candidate_picker.py` (`_ClickLabel`, `_CandidatePickerDialog`), `plot_colors.py` (`plt_colors`) |
| `gui/analyticum_window.py` | `gui/analyticum/analyticum_window.py` |
| `gui/styles/app_theme.py`, `gui/assets/Preparatrium_bg.png`, `Preparatrium_icon.png` | unchanged |

### Deviations from the step-2 proposal
- `core/kymograph/panorama.py` was not created. `KymoModel.build_panorama` and `KymoController._compute_smoothing` keep caches on the object, so they stay methods (3.7). `core/kymograph/smoothing.py` holds only `brightness_contrast`.
- `core/io/metadata.py` has no `read_metadata` / `normalize_*` functions. The JPK reader is `core/io/jpk.py` `read_metadata_jpk`, and the never-called helpers were archived.
- `core/io/stack_loading.py` has five small functions instead of one `assemble_stack`, so the widget keeps its loop, messages and update order.
- New files not in the proposal:
  - back end: `core/export/render.py`, `core/processing/histogram.py`;
  - MoviTrack GUI: `gui/movitrack/constants.py`, `figures.py`, `editor_constants.py`;
  - polymer GUI: `gui/polymers/candidate_picker.py`, `plot_colors.py`, `tracker_view.py`;
  - main window: `gui/panel_switching.py`.
- The GUI mixin files have the names listed above, not the proposed ones (`movitrack_exports.py`, `drift_preview.py` + `drift_export.py` only). The idea is the same: one mixin per topic.
- Still over 400 lines: `gui/loader/filters_panel.py` (482) and `gui/loader/loader_panel.py` (422). Both are one coherent topic each.

### Archive (unused, kept, never imported)

| Old | New |
|---|---|
| `Working_version/` (incl. its `.pyc`) | `archive/Working_version/` (pyc deleted) |
| `Old codes/` | `archive/old_codes/` |
| `core/afm_data.py`, `core/jpk_metadata_extraction.py`, `core/nanolocz_bridge.py` | `archive/unused/core/` |
| `export/io_h5.py` (empty) | deleted (empty file) |
| `gui/main.py` (tkinter launcher), `gui/metadata_reader.py`, `gui/AFMImage.py`, `gui/Metadata_.py`, `gui/Size-o-matic`, `gui/preparatrium_drift.py`, `gui/styles/temple_style.py` (syntax error), `gui/PreparAtrium.code-workspace` | `archive/unused/gui/` |
| `gui/02_Extract_Channels_Full_Metadata.py` | `archive/unused/gui/` (identical copy of the Photosynthesis script) |
| `Minimalistic reader.py`, `t_msd.py` (manual script; its scenario is now `test_msd_tracking_and_tracers`) | `archive/unused/` |
| `src/preparatrium/` (hello-world stub), `tests/test_app.py` (its test), `tests/dvefb we.json` | `archive/unused/` |
| `gui/assets/Preparatrium_bg.jpg`, `Preparatrium_bg1.png`, `Preparatrium_bg2.png` | `archive/unused/assets/` |
| all `__pycache__/` | deleted |

### Example data

| Old | New |
|---|---|
| `1-SP5-5/` | `examples/jpk_hsafm_1-SP5-5/` |
| `.test/` | `examples/jpk_series_small/` (contains `Other files/` with `.asd`, `.stp`) |
| `.qi test/` | `examples/jpk_qi/` |
| `.asd files/` | `examples/asd/` |
| `save test/` | `examples/video_with_metadata/` |
| `X.avi` | `examples/video/X.avi` |
| `Exp003 DNA train … .csv/.png` | `examples/analyticum/` |
| `Templates/Template_Operations.json` | stays (`Templates/` is where the app saves templates) |

---

## Decisions (approved by Laura, 2026-11-26)

1. Example data moves to `examples/`.
2. Package `preparatrium/core` + `preparatrium/gui`; `src/` archived.
3. Big widgets split into mixin classes.
4. Dead methods that are bug evidence (B01, B11, B25) stay in place; the optical-flow crop/rescale moves to `core/drift/optical_flow.py`.
5. `KymoModel` / `KymoController` keep their class form in `core/kymograph/`; heavy methods become functions.

## Step log

### 3.1 Clean up
- Moved to `archive/`: `Working_version/`, `Old codes/` (→ `archive/old_codes/`), the unused modules listed in the archive table, `src/` stub with `tests/test_app.py`, unused background images.
- Deleted: all committed `__pycache__/` and `.pyc`, the empty `export/io_h5.py`.
- `Requirements.txt` → `requirements.txt` (runtime; only `opencv-python-headless`; `AFMReader==0.0.7`), `requirements-dev.txt` (pytest, black, flake8), `requirements-lock.txt` (`pip freeze` of the baseline environment).
- `.gitignore` added.
- `run_preparatrium.py`, `run_analyticum.py`: removed the `pip install` on every launch and the terminal clear (B15).
- `pyproject.toml`: pytest `pythonpath` `src` → `.`.
- Tests: 159 passed, 25 xfailed (identical baseline). Both entry points start headless.

### 3.2 Photosynthesis as reference
- Laura's `Photosynthesis-main/` (11 files: FIJI/Jython scripts, Python JPK extraction scripts, README) moved unchanged to `legacy/photosynthesis/` (SHA-256 of every file checked before/after).
- `legacy/README.md` explains what it is and that nothing imports it.
- `tests/test_structure.py`: fails if app code imports from `legacy/` or `archive/`.
- `archive/unused/gui/02_Extract_Channels_Full_Metadata.py` is an identical copy of `legacy/photosynthesis/02_Extract_Channels_Full_Metadata.py`.

### 3.2b Example data
- Moved with `git mv` (content unchanged) as in the "Example data" table: `1-SP5-5/` → `examples/jpk_hsafm_1-SP5-5/`, `.test/` → `examples/jpk_series_small/`, `.qi test/` → `examples/jpk_qi/`, `.asd files/` → `examples/asd/`, `save test/` → `examples/video_with_metadata/`, `X.avi` → `examples/video/`, `Exp003 …` → `examples/analyticum/`.
- Updated `tests/conftest.py` and the paths quoted in `docs/bugs/`.
- Tests: identical baseline.

### 3.3 Package skeleton
- `core/` → `preparatrium/core/`, `gui/` → `preparatrium/gui/` (`git mv`, files unchanged except imports); `__init__.py` added.
- All imports rewritten from `core.` / `gui.` to `preparatrium.core.` / `preparatrium.gui.` (also imports inside functions and monkeypatch target strings in tests). Relative imports in `kymo_panel.py`, `kymo_manager.py` made absolute.
- `preparatrium/paths.py`: `PROJECT_ROOT`, `TEMPLATES_DIR`. `AFMLoaderWidget._templates_dir` uses it so templates stay in `<repo>/Templates` (before, the path was computed from the file location, which changed).
- `pyproject.toml`: package found at the repository root, `testpaths = ["tests"]`.
- Tests: identical baseline; both entry points start.

### 3.4 Existing core modules → back-end folders
- Split (functions copied verbatim with their comments, in original order; each new file imports only what it uses): `afm_filters`, `masked_flatten`, `drift_tools`, `msd_tools`, `polymer_tools`, `polymer_track`, `session_name`, `ui_utils` — exactly as in the core/ table above.
- Renamed whole (`git mv`): `segmentation_tools` → `processing/segmentation.py`, `preloader_hsafm` → `io/jpk_folder.py`, `particle_drift` → `drift/particle_tracking.py`, `drift_model` → `drift/model.py`, `drift_pipeline` → `drift/pipeline.py`, `kymo_tools` → `kymograph/extract.py`, `particle_vectors` → `movitrack/particle_vectors.py`, `video_annotations` → `annotations.py`.
- The Qt parts of `session_name` (QSettings dialogs) and `ui_utils` (`WrappedLabel`, `frame_to_qimage_safe`) moved to `preparatrium/gui/widgets/`. `preparatrium/core` has no Qt import any more (new check in `tests/test_structure.py`).
- No function was renamed. Imports updated everywhere (also in tests; three tests that used the `session_name` module object now use `core.session` / `gui.widgets.file_dialogs`).
- Tests: identical baseline; both entry points start.

### 3.5a Loader back end: file reading (`core/io/`)
Moved from `gui/afm_loader.py` (code unchanged; `self.X(...)` calls inside became parameters so the call chain is the same):

| Old (afm_loader) | New | Rename |
|---|---|---|
| `_natural_path_key` | `core/io/tiff.py` | `natural_path_key` |
| `load_tiff_with_metadata` (method) | `core/io/tiff.py` `load_tiff_with_metadata(tiff_path, read_metadata)` | – |
| `_read_metadata_jpk` (method) | `core/io/jpk.py` `read_metadata_jpk(path)` | – |
| `meta_aliases` (in `__init__`), `resolve_meta_value` (method) | `core/io/metadata.py` `META_ALIASES`, `resolve_meta_value(meta, key, alias_table)` | – |
| `_persist_z_scale_metadata` | `core/io/metadata.py` | `persist_z_scale_metadata` |
| `_zero_asd_z_offset`, `_find_asd_cache`, `_read_asd_cache`, `_load_and_cache_asd` | `core/io/asd.py` | leading `_` dropped |
| ASD loop in `preview_folder_contents` | `core/io/asd.py` `convert_asd_folder` | new function |
| QI block of `_read_file_to_frames`; QI loop in `preview_folder_contents` | `core/io/jpk_qi.py` `read_qi_file`, `convert_qi_folder` | new functions |
| STP loop in `preview_folder_contents` | `core/io/spm_stp.py` `convert_stp_folder` | new function |
| `_zero_baseline_per_frame`; `_read_file_to_frames` (ASD/QI/TIFF/JPK routes) | `core/io/stack_loading.py` `zero_baseline_per_frame`, `read_file_to_frames(p, read_metadata)` | `_` dropped |
| `_preprocess_folder_if_needed` | `core/io/folder_cache.py` `preprocess_folder_if_needed(folder, read_file_to_frames)` | – |
| sidecar, frame reading, calibration check, metadata build in `load_video` | `core/io/video.py` `find_video_sidecar`, `read_video_sidecar`, `read_video_frames`, `parse_video_calibration`, `build_video_meta` | new functions |
| `numpy_to_qimage` (Qt) | `gui/widgets/qimage.py` | – |

- The widget methods keep their names and signatures and call the core functions (`resolve_meta_value`, `_read_metadata_jpk`, `load_tiff_with_metadata`, `_read_file_to_frames`, `_preprocess_folder_if_needed`).
- `_read_file_to_frames` keeps the `.stp/.spm/.stm`, `.h5/.hdf5`, `.avi` routes to the undefined `self._load_*` methods in the widget, so B03 behaves as before.
- Archived (never called): `normalize_meta_with_aliases` and the methods `_is_metadata_frame`, `_parse_metadata_frame`, `build_stack_from_tiffs`, `update_metadata_json`, `_make_metadata_frame`, `_make_thumbnail`, `_after_basic_filters`, `_on_processing_finished`, `populate_list` → `archive/unused/gui/afm_loader_unused_methods.py`.
- Only timing difference: in `load_video`, the video file is now closed before the warning dialog appears (was after).
- New baseline tests, recorded on the code *before* this step: STP folder with an existing cache, double-click conversion of QI and ASD folders. Tests: identical baseline; both entry points start.

### 3.5b Loader back end: stack assembly
From `AFMLoaderWidget.on_list_selection_changed` to `core/io/stack_loading.py` (new functions, code unchanged):
- `prepare_file_frames(img, file_meta)`: shape check and JPK per-frame zero shift (B04).
- `combine_frames(all_frames, allow_mixed_sizes)`: concatenation and the two size messages; returns `(stack, message)`; the widget shows the message (same text).
- `derive_real_fps(meta, resolve)`: FPS fallback (still uses the undefined `frame_time`, B10).
- `normalize_z(new_stack, file_metas)`, `z_range_metadata(stack, zmax_list, is_asd_stack)`: Z shift and the Z range keys (same keys, same order).
- The widget keeps the file loop, error message, widget updates and their order.
- New baseline test (recorded before this step): two selected files of different sizes, strict and mixed mode.

### 3.5c Loader back end: filters, templates, grayscale (`core/processing/`)
| Old (`AFMLoaderWidget`) | New |
|---|---|
| frame loop of `apply_filters` | `basic_filters.py` `apply_basic_filters(stack, level_method, flat_method, low, high)` |
| `line_options` + frame loop of `apply_advanced_pipeline` | `advanced_pipeline.py` `LINE_OPTIONS`, `apply_advanced_pipeline(stack, line_setting, ...)` |
| percentile clip in `on_histogram_slider_changed` | `histogram.py` `histogram_clip_stack` |
| frame loop of `_apply_remove_lines` | `remove_lines.py` `remove_lines_in_frames` |
| `template_operations` table (in `__init__`), loop of `_apply_template`, JSON in `_save_current_template` / `_load_template` | `templates.py` `TEMPLATE_OPERATIONS`, `apply_template(...)`, `write_template`, `read_template` |
| statistics of `_recompute_grayscale_max` | `grayscale.py` `grayscale_metadata` |

- The panel values are read in the widget and passed in. `apply_template` gets the current panel values as a dict (they were read inside the loop before; nothing changes them during the loop) and keeps B18/B19 as they were.
- Name bindings checked: `median_filter` is the PreparAtrium one (the loader's later import had overridden SciPy's), `polynomial_flatten`/`remove_plane`/`row_median_align` are playNano's — same as before.
- `tests/test_afm_history.py` patches the filter functions in their new modules.
- New baseline tests (recorded before this step): histogram slider preview (valid and invalid range), template save + load + apply.

### 3.5d Loader back end: saving (`core/export/`)
- `core/export/video.py`: `write_metadata_json` (JSON of `save_metadata_and_video`), `write_avi(path, fourcc, fps, size, frames)` (the two XVID writers; frames are rendered by the GUI and passed as a generator, so each frame is still rendered and written one after the other).
- `core/export/frames.py`: `write_frame_image`, `frame_metadata`, `write_frame_metadata` (from `save_frame_and_metadata`).
- New baseline test (recorded before this step): loader video + frame export (file names, both metadata JSON files, decoded raw and overlay videos, saved PNG).
- `gui/afm_loader.py` is now 2,584 lines of widget code; it is split into sub-widgets in step 3.10.

### 3.6 Drift
Most drift computation was already in core (now `core/drift/`). Moved from `gui/drift_panel.py`:

| Old (drift_panel) | New | Rename |
|---|---|---|
| `read_avi_frames` | `core/io/video.py` | – |
| `numpy_to_qimage` (Qt; differs from the loader's) | `gui/widgets/qimage.py` | `numpy_to_qimage_copy` |
| mask + ECC + mask propagation in `DriftWindow.align_initial_ecc` | `core/drift/pipeline.py` `initial_ecc_global(stack)` | new function |
| crop and 0–255 rescale in `finish_optical_flow` (B01, unreachable) | `core/drift/optical_flow.py` `crop_to_mask_union`, `rescale_to_uint8` | new functions |
| display scaling in `_raw_frame` | `core/export/render.py` `display_uint8(frame, meta, valid_mask)` | new function |
| XVID writer, export JSON, `_json_default`, alpha PNG in `save_fine_aligned_video` / `_save_alpha_frames` | `core/export/video.py` `open_xvid_writer`, `write_export_metadata`, `json_default`, `write_alpha_png` | new functions |

- The crop after ECC stays in the panel inside its `try/except ValueError`, exactly as before (so only crop errors show the "no valid frame coverage" message).
- `finish_optical_flow` itself stays in the panel (decision 4).
- New baseline test (recorded before this step): drift *Load video* with sidecar, transparent PNG frames and overlay video of an ECC export.

### 3.7 Kymographs
- `gui/kymo_model.py` → `core/kymograph/model.py` and `gui/kymo_controller.py` → `core/kymograph/controller.py` (`git mv`; no Qt in either). `KymoModel` / `KymoController` keep their methods and state (decision 5).
- Heavy methods became functions; the methods call them with the same values:

| Old | New |
|---|---|
| optional-skimage fallbacks, `_order_centerline_points`, body of `KymoModel.detect_polymers` | `core/kymograph/polymer_detection.py` `detect_polymers(raw_img, ..., polymers)` (appends to the model's list, as before) |
| `KymoController.detect_polymer_edges`, `_select_segment_with_templates` | `core/kymograph/edges.py` `detect_polymer_edges`, `select_segment_with_templates` |
| `detect_slope_segments`, `compute_fit_for_segment`, `compute_disassembly_rate`, `classify_phase` | `core/kymograph/rates.py` |
| `apply_brightness_contrast` | `core/kymograph/smoothing.py` `brightness_contrast` |

- Not extracted: `KymoModel.build_panorama` and `KymoController._compute_smoothing` keep caches on the object between calls; they stay methods (deviation from the proposal, to avoid changing that state handling).
- Both definitions of `manual_pick_profile` stay (B11).
- `gui/kymo_analyzer.py` and `gui/kymo_manager.py` (matplotlib drawing / window) stay in the GUI.

### 3.8 MoviTrack
- Back-end helpers of the MoviTrack window, mask editor, MSD panel and polymer tracker became module functions (code unchanged; the methods call them with the same values):

| Old | New |
|---|---|
| uint8 conversion, Z range, skeleton parameters and pixel size from metadata; `MaskEditorDialog._display_range` | `core/movitrack/frames.py` `to_uint8`, `meta_z_range`, `skeleton_params_from_meta`, `pixel_size_nm`, `display_range` |
| MoviTrack `sample_mask_otsu`, `clean_mask` (differ from the drift versions) | `core/movitrack/masks.py` |
| Farneback flow, grid averaging, per-step mean, vector table, mask labels | `core/movitrack/vector_field.py` |
| residence heatmap, panoramic mean image | `core/movitrack/heatmap.py` `residence_map`, `panorama` |
| heatmap/vector CSVs, masked video `.npz` + preview AVI, profile CSVs, MSD CSVs, polymer tracking CSVs | `core/movitrack/export.py` |
| item measurement in the mask editor | `core/polymers/measurements.py` `measure_item` |
| `_get_component_by_label` (polymer tracker) | `core/polymers/object_tracking.py` `get_component_by_label` |

- `polymer_tracker_dialog._pixel_size_nm` was an exact copy of the MoviTrack function. Both now use `core/movitrack/frames.pixel_size_nm`.
- Missing imports in the GUI files that the moved code needed (`persistence_stats`, `nd_label`) were added.
- The leftover fit with undefined names at the end of `_finish_path` stays where it is (new bug B28).
- New baseline test, recorded before this step: MoviTrack exports (CSVs, `.npz`, preview AVI, and loading the masked video).
- The full suite sometimes ends with a segmentation fault. The same happens on the code before this step (new bug B29), so it is not caused by the reorganization.

### 3.9 Polymers
- Most of the polymer back end was already in `core/polymers/` after steps 3.4 and 3.8: skeleton, measurements, persistence, object tracking, segment motion.
- `PolymerTrackerDialog.run`: the mean step per frame (from the motion decomposition) moved to `core/polymers/segment_motion.py` `mean_translation_step(result, px_x, px_y)` (code unchanged).
- Staying in the GUI, because they are display or dialog code:
  - `PolymerTrackerDialog._render` (cv2 overlay drawing) and `_plot` / `plt_colors` (matplotlib);
  - `PolymerDetectionDialog`, which already calls `KymoModel.detect_polymers` → `core/kymograph/polymer_detection.py`;
  - the mask editor's `_segment_all`, `_apply_watershed` and `_detect`, which loop over frames with a progress dialog and already call `core` functions.
- New baseline test, recorded before this step: the tracker's *Run* (tracking result + status line).

### 3.10a GUI files into sub-packages
- `git mv` only, plus import rewriting (also in tests and `run_analyticum.py`):

| Old | New |
|---|---|
| `gui/afm_loader.py` | `gui/loader/loader_panel.py` |
| `gui/drift_panel.py` | `gui/drift/drift_panel.py` |
| `gui/kymo_panel.py`, `kymo_canvas.py`, `kymo_analyzer.py`, `kymo_manager.py` | `gui/kymograph/` (same names) |
| `gui/movitrack_window.py` | `gui/movitrack/movitrack_window.py` |
| `gui/movitrack_mask_editor.py` | `gui/movitrack/mask_editor.py` |
| `gui/movitrack_msd_panel.py` | `gui/movitrack/msd_panel.py` |
| `gui/polymer_dialog.py`, `polymer_tracker_dialog.py` | `gui/polymers/` (same names) |
| `gui/analyticum_window.py` | `gui/analyticum/analyticum_window.py` |

- `VerticalButton` moved from `gui/main_window.py` to `gui/widgets/vertical_button.py`, and `PlotWindow` moved from the drift panel to `gui/drift/plot_window.py` (code unchanged).
- One full-suite run crashed during garbage collection (B29, notes updated); the rerun passed.

### 3.10b Loader split into mixins
- `AFMLoaderWidget` (`gui/loader/loader_panel.py`) now inherits from ten mixin classes, one file each, plus `QWidget`. Every method moved verbatim (decision 3):

| File | Mixin | Methods |
|---|---|---|
| `file_browser.py` | `FileBrowserMixin` | folder preview, enter / up / open folder or files, explorer, parent combo, file preview |
| `file_selection.py` | `FileSelectionMixin` | `_populate_from_folder`, `_populate_from_file_list`, `on_list_selection_changed`, `_on_toggle_mixed_sizes` |
| `metadata_panel.py` | `MetadataPanelMixin` | `resolve_meta_value`, `_read_metadata_jpk`, `load_tiff_with_metadata`, `_read_file_to_frames`, `update_metadata_panel` |
| `video_panel.py` | `VideoPanelMixin` | `load_video`, `edit_video_calibration` |
| `filters_panel.py` | `FiltersPanelMixin` | basic and advanced filters, histogram / grayscale range, accept / restart, history |
| `advanced_tools.py` | `AdvancedToolsMixin` | object mask, masked flatten, FFT clean, remove lines |
| `preview.py` | `PreviewMixin` | `_preview_target`, `_raw_frame`, `_overlay_frame`, `update_preview`, `_update_colorbar` |
| `playback.py` | `PlaybackMixin` | play / stop / speed / frame stepping |
| `save_panel.py` | `SavePanelMixin` | `send_to_drift`, `open_movitrack`, `save_metadata_and_video`, `save_frame_and_metadata` |
| `templates_panel.py` | `TemplatesPanelMixin` | template builder methods |

- Some methods stay in `loader_panel.py`: the `processed_stack` property, both `closeEvent` definitions (B25: the later one still wins), `resizeEvent`, `eventFilter`, `_load_settings`, and the `AFMLoaderWindow` alias.
- `__init__` (783 lines) was cut at its section comments into `_build_<section>()` methods. They are called in the same order. Local layouts that one section creates and a later one uses are passed as arguments and return values (for example `top_bar`, `level_grid`, `explorer_col`). The *Window / state / fonts* part and *Timer + initial load* stay in `__init__`. Each `_build_*` lives in the file of its topic; the layout and connection sections stay in `loader_panel.py`.
- Automatic checks:
  - every old method has an identical AST in the new class;
  - every global name a method uses is bound to the same object as in the old module (this matters for the doubly imported `median_filter` / `gaussian_filter`);
  - no closure captures a local that is assigned again later in `__init__`;
  - flake8 finds no undefined names.
- Test harness: `tests/conftest.py` now closes leftover windows and collects garbage after each test (B29). Before, full runs crashed now and then; with it, 3 out of 3 runs passed and the suite runs in 55 s instead of 207 s.

### 3.10c Drift panel split into mixins
- `DriftWindow` (`gui/drift/drift_panel.py`, now 358 lines) inherits from eight mixins in `gui/drift/`. Method code is unchanged:

| File | Mixin | Content |
|---|---|---|
| `drift_loading.py` | `DriftLoadingMixin` | `reset_and_load_stack`, `load_video`, default names, open kymograph / MoviTrack |
| `drift_preview.py` | `DriftPreviewMixin` | frame display and annotations, preview label setup |
| `drift_trim.py` | `DriftTrimMixin` | accept / discard preview, trim, restore original, progress |
| `drift_alignment.py` | `DriftAlignmentMixin` | ECC and template-matching runs and viewers, drift plot |
| `drift_optical_flow.py` | `OpticalFlowMixin` | `finish_optical_flow`, `update_optical_flow_frame` (unreachable, B01) |
| `drift_particles.py` | `ParticlePickingMixin` | point picking and particle-tracking alignment |
| `drift_layout.py` | `DriftLayoutMixin` | `_build_left_column`, `_build_right_column` (from `__init__`) |
| `drift_export.py` | `DriftExportMixin` | `save_fine_aligned_video`, `_save_alpha_frames`, `_json_default` |

- `__init__` was cut into `_build_*` methods at its section comments. Only the `grid` layout is passed between them. The local re-import of `QSizePolicy` in `__init__` binds the same class as the module-level import, so it is not passed around.
- `resizeEvent` and `eventFilter` stay in `drift_panel.py`.
- Same automatic checks as in 3.10b: no problems.

### 3.10d MoviTrack window and mask editor split into mixins
- Module-level definitions moved out first (code unchanged):
  - `VECTOR_STEP`, `GRID_PRESETS`, `FLOW_FIRST_LAST`, `FLOW_CONSECUTIVE`, `ANGLE_PALETTES` → `gui/movitrack/constants.py`;
  - `_new_figure`, `_particle_skeleton_figure` → `gui/movitrack/figures.py`;
  - `COLORS`, `MAX_UNDO`, `SCOPES` → `gui/movitrack/editor_constants.py`;
  - `RoiPickerDialog` → `gui/movitrack/roi_picker.py`.
  
  The old modules import them back, so `movitrack_window._particle_skeleton_figure` still works.
- `MoviTrackWindow` (`movitrack_window.py`, 272 lines) and its mixins:
  - `masks_panel.py` `MoviTrackMasksMixin`: masks, masked video, mask editor, ROI, tracker;
  - `video_area.py` `MoviTrackVideoMixin`;
  - `heatmap_panel.py` `MoviTrackHeatmapMixin`;
  - `vectors_panel.py` `MoviTrackVectorsMixin`;
  - `vector_export.py` `MoviTrackVectorExportMixin`.
  
  `__init__`, `eventFilter` and `resizeEvent` stay in the main file.
- `MaskEditorDialog` (`mask_editor.py`, 289 lines) and its mixins:
  - `editor_frames.py`: navigation, playback, mouse mode;
  - `editor_segmentation.py`: parameters, histogram, segmentation, watershed, undo, apply;
  - `editor_polymers.py`: detection, measuring, cut / join / delete;
  - `editor_drawing.py`: mouse painting, paths, overlays, palettes, redraw (B28 is here now);
  - `editor_results.py`: tables, profile and timeline plots, CSV export, units;
  - `editor_layout.py`: layout parts of `_build_ui`.
  
  `_build_ui` (283 lines) was cut into `_build_<box>()` methods in the same way as `__init__` in 3.10b. Only layouts and group boxes are passed between them.
- Test patch targets now point to the module that holds the patched code (glue):
  - `movitrack_window.save_dialog` → `masks_panel.save_dialog` (test_particle_skeletons);
  - `mask_editor.segment_frame` → `editor_segmentation.segment_frame` (test_temporal_watershed).
- Checks: identical method ASTs, except the split `_build_ui`. Identical global bindings; the moved constants are equal values. No new undefined names.

### 3.10e Main window, kymograph manager, polymer tracker
- `MainWindow`: `animate_right_panel`, `open_drift_panel`, `close_drift_panel`, `open_kymo_panel` and `close_kymo_panel` moved to `gui/panel_switching.py` `PanelSwitchingMixin`. `main_window.py` is 238 lines.
- `KymoManager` (matplotlib window, flagged; it has no Qt base class):
  - controls moved to `gui/kymograph/kymo_manager_controls.py` `KymoControlsMixin`;
  - slope lists, export and boxplot moved to `kymo_manager_lists.py` `KymoSlopeListsMixin`.
- `PolymerTrackerDialog`:
  - `_ClickLabel` and `_CandidatePickerDialog` moved to `gui/polymers/candidate_picker.py`;
  - `plt_colors` moved to `gui/polymers/plot_colors.py`;
  - `_render` and `_plot` moved to `gui/polymers/tracker_view.py` `TrackerViewMixin`.
- Same automatic checks as in 3.10b: no problems.
- Runs of more than two blank lines (left over from earlier moves) were collapsed to two in the GUI files. The AST was checked to be unchanged.

### 3.10f Unused imports, bug locations
- Unused top-level imports were removed from the GUI files (most were left in the main class files when their methods moved to mixins). This was done conservatively:
  - only standard library, PySide6, numpy, scipy, cv2, scikit-image and `preparatrium` imports were touched;
  - matplotlib, playnano, AFMReader, h5py, tifffile and PIL imports stay, because importing them can have side effects;
  - names that other modules or tests import from a module stay (re-exports, for example `_particle_skeleton_figure`, `RoiPickerDialog`);
  - doubly imported names (F811) stay, so which import wins never changes.
  
  flake8 reports no new undefined names.
- Bug docs: every `docs/bugs/B*.md` keeps its original location, marked "original code, `main` at 12493ee", and has a new **Now:** line with the file and class / function after the reorganization.
- B20 now lists *all* Spanish UI texts, including the whole polymer detection dialog. It also warns that "Percentil" is compared in `detect_polymers`, so translating that label alone would change results.

### 3.11a print → logging
- All 34 `print(...)` calls in `preparatrium/` became `logger.<level>(...)`, with `logger = logging.getLogger(__name__)` per module. The message text is unchanged: `print("text:", x)` became `logger.x("text: %s", x)`, which gives the same string.
- Levels:
  - `debug`: messages that start with "DEBUG" / "Debug";
  - `warning`: errors, "failed", "Could not", "Invalid", "WARNING" messages;
  - `info`: everything else.
- `run_preparatrium.py` and `run_analyticum.py` set up logging before the app modules are imported (`format="%(message)s"`, level DEBUG for `preparatrium`, WARNING for third-party libraries). So the same messages still appear in the terminal as plain text. The one difference: they go to stderr instead of stdout.

### 3.11b Comments and docstrings in English
- 57 Spanish comments and docstrings in `preparatrium/` were translated to English (same meaning; markers such as "← THIS IS THE KEY" were kept). The check: the AST of every file is identical apart from docstring text.
- UI text was not changed. B20 lists all remaining Spanish texts the user sees.

## Original questions (answered above)

1. **Example data move:** OK to move the data folders into `examples/` with the names above (git
   records them as renames; no file content changes)? Or keep them at the root?
2. **Package folder:** `preparatrium/core` + `preparatrium/gui` (imports become `preparatrium.core...`),
   as in your outline. `src/` is archived. OK?
3. **Mixins for splitting the big widgets** (see above) instead of separate sub-widget objects - chosen
   because it changes no behaviour. OK?
4. **Dead code inside live classes:** `DriftWindow.finish_optical_flow` (B01), the first
   `KymoController.manual_pick_profile` (B11) and the first `AFMLoaderWidget.closeEvent` (B25) are never
   used. Proposal: keep them in place (they are bug evidence; removing them is part of the fix), and only
   move the optical-flow crop/rescale into `core/drift/optical_flow.py`. Or should they go to `archive/`?
5. **KymoModel / KymoController** keep their class form in `core/kymograph/` (they hold state; turning
   them into pure functions would mean rewriting them). Their heavy methods become plain functions
   (`edges.py`, `rates.py`, ...) that the class methods call. OK?
