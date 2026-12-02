# Architecture

PreparAtrium is a desktop app (PySide6) for preparing and analysing high-speed AFM videos: load AFM files,
filter them, correct drift, then analyse them with kymographs, MoviTrack (motion, masks, MSD) and polymer
tracking. A second, small app, **Analyticum**, compares the CSV files that PreparAtrium exports.

```
run_preparatrium.py   → preparatrium.gui.main_window.MainWindow
run_analyticum.py     → preparatrium.gui.analyticum.analyticum_window.AnalyticumWindow
```

## Two layers

| Layer | Folder | Contains | Rule |
|---|---|---|---|
| Back end | `preparatrium/core/` | file reading, filters, drift correction, kymographs, tracking, MSD, polymer measurements, export writing | **no Qt import** (checked by `tests/test_structure.py`) |
| Front end | `preparatrium/gui/` | windows, panels, dialogs, plots; reads the widget values and calls `core` | no analysis code; if a calculation is needed, it lives in `core` |

Not part of the app: `legacy/` (Photosynthesis, reference only) and `archive/` (unused PreparAtrium code).
Neither is ever imported (checked by `tests/test_structure.py`).

Between tools, data travels as a **stack** (`numpy` array, frames × height × width, heights in nm) plus a
**metadata dict** (`meta`: pixel size, scan size, frame rate, Z range, source files, …). Metadata keys
have several spellings depending on the file format; `core/io/metadata.py` `META_ALIASES` /
`resolve_meta_value` map them.

## Workflow

```mermaid
flowchart LR
    MW[Main window<br/>gui/main_window.py] --> L[AFM loader<br/>gui/loader/]
    L -- "Send to drift" --> D[Drift panel<br/>gui/drift/]
    L -- "MoviTrack" --> M[MoviTrack<br/>gui/movitrack/]
    MW -- "Kymograph button" --> K[Kymograph panel<br/>gui/kymograph/]
    D -- "Kymograph" --> K
    D -- "MoviTrack" --> M
    K --> PD[Polymer detection dialog<br/>gui/polymers/polymer_dialog.py]
    K --> KM[Kymograph manager<br/>matplotlib window]
    M --> ME[Mask editor + MSD panel<br/>gui/movitrack/mask_editor.py]
    M --> PT[Polymer tracker<br/>gui/polymers/polymer_tracker_dialog.py]
    PT --> ME
    M -. "CSV exports" .-> A[Analyticum<br/>run_analyticum.py]
```

1. **Loader** (`AFMLoaderWidget`): browse folders, convert JPK / QI / ASD / STP files to cached TIFF + JSON,
   select files → stack + metadata, apply filters (plane / line levelling, smoothing, despike, masked flatten,
   FFT clean, remove lines, templates), accept them into the history, save video / frames.
2. **Drift** (`DriftWindow`): ECC, template matching or particle-based alignment, trim, export of the
   aligned video (raw, with overlays, transparent PNG frames) with metadata.
3. **Kymograph** (`KymoPanel`): draw lines or detect polymers, extract kymographs, measure slopes / rates
   (`KymoManager`, a matplotlib window).
4. **MoviTrack** (`MoviTrackWindow`): residence heatmap, vector field, particle vectors, masks (mask editor:
   segmentation, watershed, polymer profiles, MSD tracking), polymer tracker.
5. **Analyticum**: load the exported CSVs and compare them with statistics and plots.

## Which file does what

### Back end: `preparatrium/core/`

| Folder | Files |
|---|---|
| `io/` | `metadata.py` (aliases, Z-scale JSON, stack info), `jpk.py` (JPK TIFF tags), `jpk_folder.py` (HS-AFM folder via playNano), `jpk_qi.py` (QI), `asd.py`, `spm_stp.py`, `tiff.py`, `video.py` (AVI/MP4 + sidecar), `folder_cache.py` (folder conversion), `stack_loading.py` (selected files → stack) |
| `processing/` | `plane_level.py`, `line_level.py`, `median.py`, `smoothing.py`, `despike.py`, `remove_lines.py`, `advanced_flatten.py`, `fft_clean.py`, `segmentation.py`, `stack_ops.py`; the loader pipelines `basic_filters.py`, `advanced_pipeline.py`, `histogram.py`, `templates.py`, `grayscale.py` |
| `drift/` | `masks.py`, `ecc.py`, `template_matching.py`, `canvas.py`, `particle_tracking.py`, `optical_flow.py`, `model.py`, `pipeline.py` |
| `kymograph/` | `extract.py`, `model.py` (`KymoModel`), `controller.py` (`KymoController`), `polymer_detection.py`, `edges.py`, `rates.py`, `smoothing.py` |
| `movitrack/` | `frames.py`, `masks.py`, `vector_field.py`, `heatmap.py`, `particle_vectors.py`, `tracking.py`, `msd.py`, `export.py` |
| `polymers/` | `skeleton.py`, `measurements.py`, `persistence.py`, `object_tracking.py`, `segment_motion.py` |
| `export/` | `video.py` (AVI + metadata JSON), `frames.py` (single frame + metadata), `render.py` (height → 8-bit display) |
| top level | `annotations.py` (scale bar, time stamp, palettes on frames), `session.py` (session name, default file names), `analyticum.py` (CSV loading / statistics for Analyticum) |

### Front end: `preparatrium/gui/`

The large windows are split into **mixins**: one file per topic, and the window class inherits from all
of them. Method names and widget attributes are the same as before the reorganization, so for example
`loader.apply_filters()` and `loader.combo_level` still work. `__init__` / `_build_ui` are cut into
`_build_<section>()` methods that are called in the original order.

| Folder | Main class (file) | Mixins / helpers |
|---|---|---|
| `gui/` | `MainWindow` (`main_window.py`) | `panel_switching.py` |
| `loader/` | `AFMLoaderWidget` (`loader_panel.py`) | `file_browser.py`, `file_selection.py`, `metadata_panel.py`, `video_panel.py`, `filters_panel.py`, `advanced_tools.py`, `preview.py`, `playback.py`, `save_panel.py`, `templates_panel.py` |
| `drift/` | `DriftWindow` (`drift_panel.py`) | `drift_loading.py`, `drift_preview.py`, `drift_trim.py`, `drift_alignment.py`, `drift_optical_flow.py`, `drift_particles.py`, `drift_layout.py`, `drift_export.py`, `plot_window.py` |
| `kymograph/` | `KymoPanel` (`kymo_panel.py`), `KymoCanvas`, `KymoManager` (matplotlib) | `kymo_analyzer.py`, `kymo_manager_controls.py`, `kymo_manager_lists.py` |
| `movitrack/` | `MoviTrackWindow` (`movitrack_window.py`), `MaskEditorDialog` (`mask_editor.py`), `MsdPanel` | window: `masks_panel.py`, `video_area.py`, `heatmap_panel.py`, `vectors_panel.py`, `vector_export.py`, `constants.py`, `figures.py`; editor: `editor_frames.py`, `editor_segmentation.py`, `editor_polymers.py`, `editor_drawing.py`, `editor_results.py`, `editor_layout.py`, `editor_constants.py`, `roi_picker.py` |
| `polymers/` | `PolymerDetectionDialog`, `PolymerTrackerDialog` | `tracker_view.py`, `candidate_picker.py`, `plot_colors.py` |
| `analyticum/` | `AnalyticumWindow` | – |
| `widgets/` | shared widgets | `file_dialogs.py` (dialogs that remember folders), `qimage.py`, `wrapped_label.py`, `vertical_button.py` |
| `styles/`, `assets/` | theme, images | – |

One window is **not** Qt: `KymoManager` (opened from the kymograph panel) is a matplotlib (pyplot) window with
matplotlib buttons and sliders. It was flagged during the reorganization and left as it is. The other plots are
matplotlib canvases embedded in Qt widgets.

## Adding a tool

Example: a new filter, or a feature ported from Photosynthesis.

1. **Algorithm → `core/`.** Write a plain function, numpy in and numpy out, with no Qt and no file
   dialogs, in the matching folder (`core/processing/` for a filter, `core/io/` for a file format,
   `core/export/` for an output).
2. **Test it.** Add a test in `tests/` on synthetic data or a temporary copy of `examples/`. Example data
   must never be modified in place. If its output should never change, add a baseline check
   (`check("name", result)` in `tests/test_baseline.py`; record once with
   `PREPARATRIUM_BASELINE=record pytest tests/test_baseline.py -k name`).
3. **Controls → `gui/`.** Add the widgets in the `_build_<section>()` method of the panel they belong to,
   and the slot in that topic's mixin file. A topic that does not fit an existing file gets a new mixin
   file, added to the window class bases. The slot reads the widget values and calls the `core` function.
4. **Metadata.** If the tool needs metadata, read it with `resolve_meta_value`. If it adds metadata, add
   new keys to `meta` rather than renaming existing ones.
5. **Messages.** Use `logger = logging.getLogger(__name__)` instead of `print`. The entry points show all
   `preparatrium` log messages in the terminal.
6. Run `pytest` and start the app (`python run_preparatrium.py`).

## Where the Photosynthesis tools would go

The Photosynthesis scripts are in `legacy/photosynthesis/` (reference only, never imported). Most are FIJI
(Jython) scripts, so porting them means rewriting their logic in Python/numpy:

| Photosynthesis script | What it does | Place in PreparAtrium |
|---|---|---|
| `02_Extract_Channels.py`, `02_Extract_Channels_Full_Metadata.py` | JPK file → one TIFF per channel (trace/retrace) + metadata text | `core/io/jpk.py` (channel reading) + an export in `core/export/`; button in the loader's save panel (`gui/loader/save_panel.py`) |
| `02_Print_TIFF_Metadata.py` | print all TIFF tags | `core/io/jpk.py` / `core/io/metadata.py`; the loader's metadata panel already shows metadata |
| `01_Excel_Parameters.py` | read processing parameters from Excel | `core/processing/templates.py` (templates are the existing "parameter sets"); new dependency `openpyxl` would be needed |
| `04_User_Set_Scale.py` | pixel scale from TIFF metadata | `core/io/metadata.py` (scale keys); loader video calibration dialog (`gui/loader/video_panel.py`) |
| `04_Legand.py` (+ copy) | metadata legend overlay on the stack | `core/annotations.py` (scale bar / time stamp are already there); controls in `gui/loader/playback.py` (display box) |
| `03_Merge_FIJI.py` | merge two stacks side by side | new `core/processing/` or `core/export/` function; new mixin in `gui/loader/` |
| `05_Final_Manual.py`, `05_Final_Automatic.py` | full FIJI pipeline | a loader **template** (`core/processing/templates.py`) that chains the ported steps |

## Tests

- `tests/test_baseline.py`: characterization tests. Every tool's output on the example data (on temporary
  copies) is compared bit for bit with `tests/baseline/*.json|npy`. Known bugs are `xfail(strict=True)`
  with their bug ID.
- `tests/test_gui_smoke.py`: every window opens, and the full workflow runs headless.
- `tests/test_structure.py`: no Qt / GUI imports in `core`, and no `legacy/` or `archive/` imports.
- Older tests (`test_afm_*.py`, `test_movitrack_*.py`, …): kept. The stale ones are xfail (B13).
- Run: `pytest` (headless; `tests/conftest.py` sets `QT_QPA_PLATFORM=offscreen`). The STP test needs about 60 s
  (B26); skip it with `--deselect tests/test_baseline.py::test_load_stp_finishes`.

Known bugs: [BUGS.md](BUGS.md). Change history of the reorganization: [REORGANIZATION.md](REORGANIZATION.md).
