# PreparAtrium

PreparAtrium is a desktop app for **high-speed AFM videos**. It takes raw AFM data through to analysis in
one window:

1. **Load** JPK (HS-AFM series and QI), ASD, STP/SPM, TIFF or AVI/MP4 files, with their metadata.
2. **Filter** them: plane and line levelling, smoothing, despiking, masked flattening, FFT cleaning,
   removing bad scan lines, reusable filter templates.
3. **Correct drift**: ECC, template matching or particle-based alignment, then export the aligned video.
4. **Analyse** with
   - **kymographs**: lines or detected polymers, slopes and rates;
   - **MoviTrack**: residence heatmap, vector field, particle vectors, mask editor with polymer profiles and
     MSD tracking, polymer tracker.
5. Compare exported results in **Analyticum**, a second small app for the CSV files.

It builds on [playNano](https://pypi.org/project/playnano/) and [AFMReader](https://pypi.org/project/AFMReader/)
for reading AFM files, OpenCV and scikit-image for image processing, and PySide6 (Qt) for the interface.
The image-processing scripts of the *Photosynthesis* toolkit (JPK channel extraction, metadata legends,
FIJI pipelines) are kept in `legacy/photosynthesis/` as a reference, to be ported into the app later.

## Install

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # app
pip install -r requirements-dev.txt  # app + pytest, black, flake8
```

For optional AFMLevel processing on CPU, first install the CPU version of PyTorch
using the instructions at https://pytorch.org/get-started/locally/, then run
`pip install ".[ml]"`. The model weights are downloaded from Hugging Face on
first use and cached locally. This is local processing, not remote inference.
GPU processing is temporarily unavailable; select CPU in the AFMLevel controls.
In Advanced Flattening, AFMLevel's background and mask-leveling routines are
available alongside the existing masked flatten. The ML feature mask can be
generated, viewed as a red overlay, edited and exported as a TIFF stack
(`1` = feature or edge, `0` = background); it is separate from the height data.
Generate a new mask after changing the image preview.

`requirements-lock.txt` lists the exact versions the tests were recorded with. Install them with
`pip install -r requirements-lock.txt` if a newer library version changes results. Example: AFMReader 0.0.8
changed its ASD reader, so 0.0.7 is pinned (bug B27).

## Run

```bash
python run_preparatrium.py    # PreparAtrium
python run_analyticum.py      # Analyticum (compare exported CSVs)
```

Example data to try it on is in `examples/`.

## Test

```bash
pytest                                                        # everything (about 1–2 minutes)
pytest --deselect tests/test_baseline.py::test_load_stp_finishes   # without the slow STP case (B26)
```

The tests run headless. `tests/test_baseline.py` compares every tool's output with recorded results, so any
change in behaviour shows up. Known bugs are marked as expected failures with their bug number.

## Layout

```
run_preparatrium.py, run_analyticum.py   entry points
preparatrium/core/      back end: file reading, filters, drift, kymographs, MoviTrack, polymers, export (no Qt)
preparatrium/gui/       front end: windows and panels (loader/, drift/, kymograph/, movitrack/, polymers/, analyticum/)
tests/                  tests and recorded baseline results
examples/               example data
Templates/              filter templates saved by the app
legacy/photosynthesis/  Photosynthesis toolkit, reference only (not used by the app)
archive/                old and unused code, kept for reference (not used by the app)
docs/                   documentation
```

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how the app is built, which file does what, how to add a tool,
  where the Photosynthesis tools would go.
- [docs/BUGS.md](docs/BUGS.md): known bugs, one file per bug in `docs/bugs/`. New bugs: use the issue template
  `.github/ISSUE_TEMPLATE/bug_report.md`.
- [docs/REORGANIZATION.md](docs/REORGANIZATION.md): what changed in the 2026 reorganization, with the old → new
  table.
- [legacy/README.md](legacy/README.md): about the Photosynthesis reference.
- Open questions for Miguel are marked `MIGUEL:` in the code and docs (`grep -rn MIGUEL preparatrium docs`).

## Using the app

```

In MoviTrack, use **Palette** to change the colors of the original and masked
video previews. The **Video palette** selector in **Edit mask / profiles**
controls both image views and stays synchronized with MoviTrack. Palette changes
only affect display, not the underlying frames, masks, or analysis.

The particle-vector export saves a PNG and CSV using the source filename plus
`_particleV<N>` (N is the number of sampled points) by default. It starts in the source folder unless a previous
particle-vector export folder has been remembered.

After computing a particle vector map, **Show particle skeletons** displays each
tracked particle's first and last detected skeleton over the panorama. Matching
colors and particle IDs identify the tracks, labels show their frame numbers,
and dots mark the sampled points used to calculate the vectors. A track can
start or end between the first and last video frames. Particle detection uses the
minimum skeleton length, minimum width and branching settings that were applied
with the mask in **Edit mask / profiles**. Branches are shown as dashed lines;
vectors follow sampled points on the main path. These detection settings are
preserved when saving and loading a masked video. Older masked videos without
settings use the editor defaults.

In AFM Loader, processing operations are added to the history only when
**Accept preview** is pressed. A new filter preview replaces an unaccepted
filter preview; accepted operations remain in the history. Removing lines can
be repeated and undone within a preview before accepting it.

JPK stacks are vertically flipped on import. Existing TIFF caches are left
untouched; the app generates a separate cache from the original JPK files.

In AFM Loader, **Load from > Video** opens AVI or MP4 files and lists their
frames for selection. It reads a same-named `_metadata.json` or `.json` sidecar;
without one, frame dimensions and playback FPS are taken from the video and a
calibration warning is shown. **Video calibration** lets you edit scan ranges,
FPS, line rate and channel. Video frames contain display intensities, not
recoverable physical heights; colour palettes, annotations and lossy compression
cannot be reversed. Measurements of video intensity are therefore in arbitrary
units, even when a metadata file is available.
