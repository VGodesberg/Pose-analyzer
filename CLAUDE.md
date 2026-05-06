# CLAUDE.md

Guidance for Claude Code working in this repository.

## Project

**pose-analyzer** — Streamlit web app for movement analysis from uploaded videos.

Workflow:
1. User uploads a video (mp4, mov).
2. App extracts frames, runs MediaPipe Pose over them, collects keypoints per frame.
3. Metrics (joint angles, symmetry, range of motion) are computed from the keypoint time series.
4. App displays: skeleton-overlay video, interactive Plotly plots of the time series, summary metrics table.

## Stack

- Python 3.14, managed via `uv`
- Streamlit for the web app
- MediaPipe Pose (33 landmarks, 3D) for pose detection
- OpenCV for frame handling and skeleton overlay
- Plotly for interactive time-series plots
- NumPy/Pandas for data handling

## Commands

- Start app: `uv run streamlit run app.py`
- Add dependency: `uv add <package>`
- Check Python version: `uv run python --version`

## Architecture (target state)

Clear module separation, no code mixing in `app.py`:

- `app.py` — Streamlit UI only: upload widget, layout, calls into the modules
- `pose/extractor.py` — wraps MediaPipe, takes a video file, returns a DataFrame with keypoints per frame
- `pose/metrics.py` — takes a keypoint DataFrame, computes metrics (joint angles, symmetry, range)
- `pose/visualizer.py` — produces skeleton-overlay video and Plotly figures
- `pose/types.py` — dataclasses / type hints for keypoints and metrics (no magic-string chaos)

## Data formats

- Keypoint DataFrame: columns `frame`, `landmark_id`, `landmark_name`, `x`, `y`, `z`, `visibility`
- One row per frame and landmark (long format), not one row per frame with 33×4 columns

## Code style

- Type hints everywhere, including private functions
- Docstrings for every public function (short, Google-style)
- OOP only where it clearly pays off; plain data processing as functions
- No magic numbers; all thresholds as constants at the top of the file
- Language: UI in English, code identifiers in English, docstrings in English
- Error policy: tolerate broken input data, fail fast on programming errors.
  - Tolerate: missing/invalid metadata in input files (e.g. FPS, codec quirks). 
    Use a sensible default and emit warnings.warn(). The user uploaded a weird video, 
    don't punish them.
  - Fail fast: invalid arguments, missing required columns, empty inputs where 
    they shouldn't be empty, broken module state. Raise ValueError or TypeError. 
    These are bugs in the calling code, surfacing them early is helpful.

## Way of working

- Before larger changes: write a short plan (what changes, in which files, why)
- One function / one concept per commit step, not huge multi-file edits without feedback
- If a decision is unclear: ask, don't guess
- Tests are not mandatory yet (portfolio project, small scope), but functions should be written to be testable (pure functions where possible)

## Style guide

Visual style follows `~/.claude/rules/style-guides/organaize-me.md`: warm off-white, amber CTA, Plus Jakarta Sans headlines, Inter body, pill buttons, glass cards. Apply in Streamlit via `st.set_page_config` and custom CSS.
