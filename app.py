"""Streamlit UI for the pose-analyzer pipeline."""

import hashlib
import tempfile
import warnings
from pathlib import Path

import pandas as pd
import streamlit as st

from pose.extractor import extract_keypoints
from pose.metrics import MetricsResult, calculate_metrics
from pose.visualizer import positions_over_time, render_overlay_video

PAGE_TITLE: str = "pose-analyzer"
PAGE_ICON: str = "🤸"
PAGE_SUBTITLE: str = "Pose tracking and movement metrics from a single video"

ACCEPTED_EXTENSIONS: tuple[str, ...] = ("mp4", "mov", "avi", "mkv")

UPLOAD_DIR: Path = Path(tempfile.gettempdir()) / "pose_analyzer"
UPLOAD_PATH: Path = UPLOAD_DIR / "input.video"
OVERLAY_PATH: Path = UPLOAD_DIR / "overlay.mp4"
SKELETON_PATH: Path = UPLOAD_DIR / "skeleton.mp4"

STEP_EXTRACT: str = "Extracting keypoints"
STEP_OVERLAY: str = "Rendering overlay video"
STEP_METRICS: str = "Computing metrics"
STEP_DONE: str = "Done."
PIPELINE_STEPS: tuple[str, ...] = (STEP_EXTRACT, STEP_OVERLAY, STEP_METRICS)

VIEW_OVERLAY: str = "Overlay"
VIEW_SKELETON: str = "Skeleton only"
VIEW_ORIGINAL: str = "Original"
VIDEO_VIEWS: tuple[str, ...] = (VIEW_OVERLAY, VIEW_SKELETON, VIEW_ORIGINAL)

HASH_LEN: int = 16

CUSTOM_CSS: str = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', ui-sans-serif, system-ui, sans-serif;
    color: #1E252B;
}
.stApp { background-color: #FAFAF9; }

h1, h2, h3, h4, h5, h6 {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    letter-spacing: -0.025em;
    color: #1E252B;
}

.app-subtitle { color: #5C6B7A; font-size: 1.125rem; margin-bottom: 1.5rem; }

.glass-card {
    background: rgba(255,255,255,0.7);
    border: 1.2px solid rgba(0,0,0,0.07);
    border-radius: 16px;
    padding: 1.25rem 1.5rem;
    box-shadow: 0 2px 24px rgba(0,0,0,0.04);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    margin-bottom: 1.25rem;
}

div.stButton > button[kind="primary"],
div.stDownloadButton > button[kind="primary"] {
    background: #D4A855;
    color: #1E252B;
    border: none;
    border-radius: 100px;
    padding: 0.75rem 2rem;
    font-weight: 600;
    box-shadow: 0 2px 16px rgba(212,168,85,0.25);
    transition: all .3s cubic-bezier(.4,0,.2,1);
}
div.stButton > button[kind="primary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 24px rgba(212,168,85,0.4);
}

.stProgress > div > div > div > div { background-color: #D4A855; }
</style>
"""

PROGRESS_BAR_KEY: str = "progress_bar"


@st.cache_data(show_spinner=False)
def _run_extract(video_bytes_hash: str, video_path: Path) -> pd.DataFrame:
    """Cached wrapper around ``extract_keypoints``."""
    del video_bytes_hash  # used only as cache key
    bar = st.session_state.get(PROGRESS_BAR_KEY)
    cb = (lambda c, t: bar.progress(0.5 * c / t)) if bar is not None else None
    return extract_keypoints(video_path, progress_callback=cb)


@st.cache_data(show_spinner=False)
def _run_render(
    video_bytes_hash: str, video_path: Path, df: pd.DataFrame
) -> tuple[Path, Path]:
    """Cached wrapper around ``render_overlay_video``."""
    del video_bytes_hash
    bar = st.session_state.get(PROGRESS_BAR_KEY)
    cb = (
        (lambda c, t: bar.progress(0.5 + 0.5 * c / t))
        if bar is not None
        else None
    )
    render_overlay_video(
        video_path=video_path,
        body_positions_df=df,
        output_path=OVERLAY_PATH,
        skeleton_only_path=SKELETON_PATH,
        progress_callback=cb,
    )
    return OVERLAY_PATH, SKELETON_PATH


@st.cache_data(show_spinner=False)
def _run_metrics(df: pd.DataFrame) -> MetricsResult:
    """Cached wrapper around ``calculate_metrics``."""
    return calculate_metrics(df)


def _save_upload(uploaded_file) -> str:
    """Persist the upload to ``UPLOAD_PATH`` and return its content hash."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    data = uploaded_file.getbuffer()
    UPLOAD_PATH.write_bytes(data)
    return hashlib.sha1(data).hexdigest()[:HASH_LEN]


def _run_step(label: str, status, fn, *args, **kwargs):
    """Run one pipeline step, surface warnings, fail fast on bugs."""
    status.write(label)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fn(*args, **kwargs)
    for w in caught:
        st.warning(f"{label}: {w.message}")
    return result


def run_pipeline(
    video_hash: str,
) -> tuple[pd.DataFrame, Path, Path, MetricsResult]:
    """Execute extract → render → metrics with a progress bar."""
    status = st.empty()
    progress_container = st.empty()
    bar = progress_container.progress(0.0)
    st.session_state[PROGRESS_BAR_KEY] = bar
    try:
        df = _run_step(
            STEP_EXTRACT, status, _run_extract, video_hash, UPLOAD_PATH
        )
        overlay, skeleton = _run_step(
            STEP_OVERLAY, status, _run_render, video_hash, UPLOAD_PATH, df
        )
        result = _run_step(STEP_METRICS, status, _run_metrics, df)
    finally:
        progress_container.empty()
        st.session_state.pop(PROGRESS_BAR_KEY, None)

    status.write(STEP_DONE)
    return df, overlay, skeleton, result


def _render_header() -> None:
    """Render page title and subtitle."""
    st.markdown(f"# {PAGE_TITLE}")
    st.markdown(
        f'<div class="app-subtitle">{PAGE_SUBTITLE}</div>',
        unsafe_allow_html=True,
    )


def _render_results(
    df: pd.DataFrame,
    overlay: Path,
    skeleton: Path,
    result: MetricsResult,
) -> None:
    """Render video panel, summary table, and optional per-frame detail."""
    st.markdown("### Video")
    view = st.radio(
        "Video view",
        VIDEO_VIEWS,
        horizontal=True,
        label_visibility="collapsed",
    )
    video_for_view = {
        VIEW_OVERLAY: overlay,
        VIEW_SKELETON: skeleton,
        VIEW_ORIGINAL: UPLOAD_PATH,
    }[view]
    video_width_pct = st.slider("Video width (%)", 10, 100, 40, step=5)
    side = (100 - video_width_pct) / 2
    _, col2, _ = st.columns([side, video_width_pct, side])
    with col2:
        st.video(str(video_for_view))

    st.markdown("### Summary metrics")
    st.dataframe(result.summary, use_container_width=True)

    if st.toggle("Show per-frame angles & symmetry", value=False):
        st.markdown("#### Per-frame values")
        st.dataframe(result.per_frame, use_container_width=True)
        st.markdown("#### Landmark positions over time")
        st.plotly_chart(positions_over_time(df), use_container_width=True)


def main() -> None:
    """Streamlit entry point."""
    st.set_page_config(
        page_title=PAGE_TITLE, page_icon=PAGE_ICON, layout="wide"
    )
    # st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    _render_header()

    uploaded = st.file_uploader(
        "Upload a video", type=list(ACCEPTED_EXTENSIONS)
    )
    if uploaded is None:
        return

    video_hash = _save_upload(uploaded)

    try:
        df, overlay, skeleton, result = run_pipeline(video_hash)
    except ValueError as e:
        st.error(str(e))
        st.stop()

    _render_results(df, overlay, skeleton, result)


if __name__ == "__main__":
    main()
