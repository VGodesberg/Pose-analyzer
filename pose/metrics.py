"""Joint-angle and symmetry metrics computed from keypoint DataFrames."""

from typing import NamedTuple

import numpy as np
import pandas as pd

LEFT_SHOULDER: str = "LEFT_SHOULDER"
RIGHT_SHOULDER: str = "RIGHT_SHOULDER"
LEFT_ELBOW: str = "LEFT_ELBOW"
RIGHT_ELBOW: str = "RIGHT_ELBOW"
LEFT_WRIST: str = "LEFT_WRIST"
RIGHT_WRIST: str = "RIGHT_WRIST"
LEFT_HIP: str = "LEFT_HIP"
RIGHT_HIP: str = "RIGHT_HIP"
LEFT_KNEE: str = "LEFT_KNEE"
RIGHT_KNEE: str = "RIGHT_KNEE"
LEFT_ANKLE: str = "LEFT_ANKLE"
RIGHT_ANKLE: str = "RIGHT_ANKLE"

ANGLE_DEFINITIONS: dict[str, tuple[str, str, str]] = {
    "left_elbow_angle":     (LEFT_SHOULDER, LEFT_ELBOW,    LEFT_WRIST),
    "right_elbow_angle":    (RIGHT_SHOULDER, RIGHT_ELBOW,  RIGHT_WRIST),
    "left_shoulder_angle":  (LEFT_HIP,      LEFT_SHOULDER, LEFT_ELBOW),
    "right_shoulder_angle": (RIGHT_HIP,     RIGHT_SHOULDER, RIGHT_ELBOW),
    "left_knee_angle":      (LEFT_HIP,      LEFT_KNEE,     LEFT_ANKLE),
    "right_knee_angle":     (RIGHT_HIP,     RIGHT_KNEE,    RIGHT_ANKLE),
    "left_hip_angle":       (LEFT_SHOULDER, LEFT_HIP,      LEFT_KNEE),
    "right_hip_angle":      (RIGHT_SHOULDER, RIGHT_HIP,    RIGHT_KNEE),
}

SYMMETRY_PAIRS: dict[str, tuple[str, str]] = {
    "elbow_symmetry":    ("left_elbow_angle",    "right_elbow_angle"),
    "shoulder_symmetry": ("left_shoulder_angle", "right_shoulder_angle"),
    "knee_symmetry":     ("left_knee_angle",     "right_knee_angle"),
    "hip_symmetry":      ("left_hip_angle",      "right_hip_angle"),
}

SUMMARY_STATS: tuple[str, ...] = ("mean", "median", "std", "min", "max")

REQUIRED_COLUMNS: tuple[str, ...] = ("frame", "landmark_name", "x", "y", "z")
COORD_AXES: tuple[str, ...] = ("x", "y", "z")
EPSILON: float = 1e-9


class MetricsResult(NamedTuple):
    """Container for per-frame metrics and summary statistics."""

    per_frame: pd.DataFrame
    summary: pd.DataFrame


def _pivot_landmarks(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot the long keypoint DataFrame to a wide table indexed by frame.

    Columns are a MultiIndex of ``(axis, landmark_name)`` where axis is one
    of ``x``, ``y``, ``z``.
    """
    return df.pivot(
        index="frame",
        columns="landmark_name",
        values=list(COORD_AXES),
    )


def _landmark_xyz(wide: pd.DataFrame, landmark_name: str) -> np.ndarray:
    """Return an ``(N, 3)`` array of (x, y, z) for a landmark across frames."""
    return wide[list(COORD_AXES)].xs(landmark_name, level=1, axis=1).to_numpy()


def _angle_degrees(
    a: np.ndarray, vertex: np.ndarray, c: np.ndarray
) -> np.ndarray:
    """Compute the angle at ``vertex`` between rays to ``a`` and ``c`` in degrees.

    All inputs must be ``(N, 3)`` arrays. NaN inputs propagate to NaN outputs.
    """
    v1 = a - vertex
    v2 = c - vertex
    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)
    cos = (v1 * v2).sum(axis=1) / (n1 * n2 + EPSILON)
    cos = np.clip(cos, -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def calculate_metrics(body_positions_df: pd.DataFrame) -> MetricsResult:
    """Compute joint angles and left/right symmetry from keypoints.

    For each frame the function computes elbow, shoulder, knee and hip
    angles (left and right), as well as the absolute difference between
    paired left/right angles ("symmetry"). NaN landmarks propagate to
    NaN angles in the per-frame table; summary statistics skip NaNs.

    Args:
        body_positions_df: Long-format keypoint DataFrame with columns
            ``frame``, ``landmark_name``, ``x``, ``y``, ``z``.

    Returns:
        ``MetricsResult`` with two wide-format DataFrames:
        ``per_frame`` (rows = frames, columns = angles + symmetries) and
        ``summary`` (rows = ``SUMMARY_STATS``, columns = same metrics).

    Raises:
        ValueError: If required columns are missing or the input is empty.
    """
    if body_positions_df.empty:
        raise ValueError("body_positions_df is empty")
    missing = [c for c in REQUIRED_COLUMNS if c not in body_positions_df.columns]
    if missing:
        raise ValueError(f"body_positions_df missing required columns: {missing}")

    wide = _pivot_landmarks(body_positions_df)

    per_frame = pd.DataFrame(index=wide.index)
    for angle_name, (a_name, v_name, c_name) in ANGLE_DEFINITIONS.items():
        a = _landmark_xyz(wide, a_name)
        v = _landmark_xyz(wide, v_name)
        c = _landmark_xyz(wide, c_name)
        per_frame[angle_name] = _angle_degrees(a, v, c)

    for sym_name, (left_angle, right_angle) in SYMMETRY_PAIRS.items():
        per_frame[sym_name] = (per_frame[left_angle] - per_frame[right_angle]).abs()

    summary = per_frame.agg(list(SUMMARY_STATS))
    summary.index.name = "statistic"

    return MetricsResult(per_frame=per_frame, summary=summary)
