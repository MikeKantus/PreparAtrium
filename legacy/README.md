# legacy/

Reference material that is kept in the repository but is **not part of the app**.

## photosynthesis/

*Photosynthesis* is Laura's toolkit for JPK image processing, added here unchanged (all scripts and its
own README):

- FIJI/ImageJ scripts (Jython, run inside FIJI): merging stacks, legends with metadata, setting the scale,
  and the manual and automatic processing pipelines (`03_*`, `04_*`, `05_*`).
- Python scripts for JPK channel and metadata extraction (`01_Excel_Parameters.py`,
  `02_Extract_Channels*.py`, `02_Print_TIFF_Metadata.py`).

Its own instructions are in [photosynthesis/README.md](photosynthesis/README.md). The file names are
kept as they were (e.g. `04_Legand.py`, while its README says `04_Legend.py`).

## Rules

- Kept **for reference only**. Nothing in `preparatrium/`, `run_*.py` or `tests/` imports or runs
  anything from `legacy/` (checked by `tests/test_structure.py`).
- Files here are not edited. Their features will be ported into the app later, **one tool at a time**:
  the algorithm as a plain function in `preparatrium/core/` with a test, and its controls in
  `preparatrium/gui/` (see `docs/ARCHITECTURE.md`, "Adding a tool").
- Unused code from PreparAtrium itself is kept separately in `archive/`.
