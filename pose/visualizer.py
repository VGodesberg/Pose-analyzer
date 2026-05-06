"""Skeleton overlay video and time-series plots for pose keypoints."""

import warnings
from pathlib import Path
from typing import Callable

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

MARKER_RADIUS: int = 4
MARKER_THICKNESS: int = -1
LINE_THICKNESS: int = 2
MARKER_COLOR_BGR: tuple[int, int, int] = (85, 168, 212)
CONNECTION_COLOR_BGR: tuple[int, int, int] = (240, 240, 240)
SKELETON_BG_COLOR_BGR: tuple[int, int, int] = (0, 0, 0)
VIDEO_FOURCC: str = "avc1"
FPS_FALLBACK: float = 30.0

LINE_COLOR_X: str = "#D4A855"
LINE_COLOR_Y: str = "#3E4550"
SUBPLOT_HEIGHT_PX: int = 140

TIMESERIES_LANDMARKS: list[str] = [
    "NOSE",
    "LEFT_SHOULDER",
    "RIGHT_SHOULDER",
    "LEFT_ELBOW",
    "RIGHT_ELBOW",
    "LEFT_WRIST",
    "RIGHT_WRIST",
    "LEFT_HIP",
    "RIGHT_HIP",
    "LEFT_KNEE",
    "RIGHT_KNEE",
    "LEFT_ANKLE",
    "RIGHT_ANKLE",
]


POSE_CONNECTIONS: frozenset[tuple[int, int]] = frozenset(
    (c.start, c.end)
    for c in mp.tasks.vision.PoseLandmarksConnections.POSE_LANDMARKS
)


def _draw_skeleton(
    canvas: "np.ndarray",
    pixels: dict[int, tuple[int, int]],
) -> None:
    """Draw pose connections and markers onto ``canvas`` in place."""
    for a, b in POSE_CONNECTIONS:
        if a in pixels and b in pixels:
            cv2.line(
                canvas,
                pixels[a],
                pixels[b],
                CONNECTION_COLOR_BGR,
                LINE_THICKNESS,
            )
    for px, py in pixels.values():
        cv2.circle(
            canvas,
            (px, py),
            MARKER_RADIUS,
            MARKER_COLOR_BGR,
            MARKER_THICKNESS,
        )


def render_overlay_video(
    video_path: Path,
    body_positions_df: pd.DataFrame,
    output_path: Path,
    skeleton_only_path: Path | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    ) -> None:
    """Render a skeleton-overlay video from keypoint positions.

    Iterates over the input video frame by frame and draws pose markers
    and connections on top using OpenCV. Landmarks with NaN coordinates
    are skipped, and connections involving any NaN endpoint are not drawn.

    Args:
        video_path: Path to the source video.
        body_positions_df: Long-format keypoint DataFrame with columns
            ``frame``, ``landmark_id``, ``x``, ``y`` (and others, ignored).
        output_path: Path to the overlay video file. Codec is ``mp4v``.
        skeleton_only_path: If given, additionally write a video of the same
            framerate and resolution containing only the skeleton on a black
            background.

    Raises:
        ValueError: If the source video cannot be opened or has zero size.
    """
    
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        total_frames = 1

    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not fps or fps != fps or fps <= 0:
        warnings.warn(
            f"Source video has no usable FPS (got {fps!r}); "
            f"falling back to {FPS_FALLBACK} fps for output.",
            stacklevel=2,
        )
        fps = FPS_FALLBACK
    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError(
            f"Invalid video resolution: {width}x{height}"
        )

    frames_grouped: dict[int, pd.DataFrame] = {
        int(f): g for f, g in body_positions_df.groupby("frame", sort=False)
    }

    fourcc = cv2.VideoWriter_fourcc(*VIDEO_FOURCC)
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    skeleton_writer = (
        cv2.VideoWriter(
            str(skeleton_only_path), fourcc, fps, (width, height)
        )
        if skeleton_only_path is not None
        else None
    )

    try:
        frame_idx = 0
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            pixels: dict[int, tuple[int, int]] = {}
            frame_df = frames_grouped.get(frame_idx)
            if frame_df is not None:
                for row in frame_df.itertuples(index=False):
                    x, y = row.x, row.y
                    if pd.isna(x) or pd.isna(y):
                        continue
                    pixels[int(row.landmark_id)] = (
                        int(round(x * width)),
                        int(round(y * height)),
                    )

            _draw_skeleton(frame_bgr, pixels)
            writer.write(frame_bgr)

            if skeleton_writer is not None:
                canvas = np.full(
                    (height, width, 3), SKELETON_BG_COLOR_BGR, dtype=np.uint8
                )
                _draw_skeleton(canvas, pixels)
                skeleton_writer.write(canvas)

            if progress_callback is not None:
                progress_callback(frame_idx + 1, total_frames)

            frame_idx += 1
    finally:
        writer.release()
        if skeleton_writer is not None:
            skeleton_writer.release()
        cap.release()


def positions_over_time(body_positions_df: pd.DataFrame) -> go.Figure:
    """Plot x and y positions of selected landmarks over the frame index.

    Produces one subplot per landmark with two lines (x and y). Selected
    landmarks are nose, shoulders, elbows, wrists, hips, knees, ankles
    (left and right where applicable).

    Args:
        body_positions_df: Long-format keypoint DataFrame with columns
            ``frame``, ``landmark_name``, ``x``, ``y``.

    Returns:
        A Plotly figure. Not displayed or saved.
    """
    n = len(TIMESERIES_LANDMARKS)
    fig = make_subplots(
        rows=n,
        cols=1,
        shared_xaxes=True,
        subplot_titles=TIMESERIES_LANDMARKS,
        vertical_spacing=0.015,
    )

    df_sub = body_positions_df[
        body_positions_df["landmark_name"].isin(TIMESERIES_LANDMARKS)
    ]

    for i, name in enumerate(TIMESERIES_LANDMARKS, start=1):
        landmark_df = df_sub[df_sub["landmark_name"] == name].sort_values("frame")
        show_legend = i == 1
        fig.add_trace(
            go.Scatter(
                x=landmark_df["frame"],
                y=landmark_df["x"],
                mode="lines",
                name="x",
                legendgroup="x",
                showlegend=show_legend,
                line=dict(color=LINE_COLOR_X),
            ),
            row=i,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=landmark_df["frame"],
                y=landmark_df["y"],
                mode="lines",
                name="y",
                legendgroup="y",
                showlegend=show_legend,
                line=dict(color=LINE_COLOR_Y),
            ),
            row=i,
            col=1,
        )

    fig.update_layout(
        height=SUBPLOT_HEIGHT_PX * n,
        template="simple_white",
        margin=dict(l=40, r=20, t=40, b=30),
        title="Landmark positions over time",
    )
    fig.update_xaxes(title_text="frame", row=n, col=1)

    return fig
