"""Pose-Keypoint-Extraktion aus Video-Dateien via MediaPipe Tasks PoseLandmarker."""

import os
import tempfile
import urllib.request
from pathlib import Path
from typing import Any
from typing import Callable

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

MODEL_URL: str = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
MODEL_DIR: Path = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH: Path = MODEL_DIR / "pose_landmarker_lite.task"

MIN_POSE_DETECTION_CONFIDENCE: float = 0.5
MIN_POSE_PRESENCE_CONFIDENCE: float = 0.5
MIN_TRACKING_CONFIDENCE: float = 0.5
NUM_POSES: int = 1

NUM_LANDMARKS: int = 33
FPS_FALLBACK: float = 30.0

KEYPOINT_COLUMNS: list[str] = [
    "frame",
    "landmark_id",
    "landmark_name",
    "x",
    "y",
    "z",
    "visibility",
]


def _ensure_model() -> Path:
    """Stellt sicher, dass die PoseLandmarker-Modelldatei lokal vorliegt."""
    if MODEL_PATH.exists():
        return MODEL_PATH

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".pose_landmarker_", suffix=".part", dir=MODEL_DIR
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        urllib.request.urlretrieve(MODEL_URL, tmp_path)
        os.replace(tmp_path, MODEL_PATH)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return MODEL_PATH


def _landmark_row(
    frame_idx: int,
    landmark_id: int,
    landmark_name: str,
    landmark: Any | None,
) -> dict[str, Any]:
    """Baut eine DataFrame-Zeile für einen Landmark; ``None`` ergibt NaN-Werte."""
    if landmark is None:
        return {
            "frame": frame_idx,
            "landmark_id": landmark_id,
            "landmark_name": landmark_name,
            "x": np.nan,
            "y": np.nan,
            "z": np.nan,
            "visibility": np.nan,
        }
    return {
        "frame": frame_idx,
        "landmark_id": landmark_id,
        "landmark_name": landmark_name,
        "x": landmark.x,
        "y": landmark.y,
        "z": landmark.z,
        "visibility": landmark.visibility,
    }


def extract_keypoints(video_path: Path,
    progress_callback: Callable[[int, int], None] | None = None) -> pd.DataFrame:
    """Extrahiert MediaPipe-Pose-Keypoints aus einem Video.

    Iteriert frame-by-frame durch das Video und führt pro Frame eine
    Pose-Detektion über das Tasks-API (``PoseLandmarker``, RunningMode VIDEO)
    aus. Frames ohne erkannte Pose erzeugen NaN-Zeilen, sodass die
    Frame-Indizierung lückenlos bleibt.

    Args:
        video_path: Pfad zu einer Video-Datei (z. B. mp4, mov).

    Returns:
        DataFrame im Long-Format mit Spalten ``frame``, ``landmark_id``,
        ``landmark_name``, ``x``, ``y``, ``z``, ``visibility``. Eine Zeile
        pro (Frame, Landmark); bei N Frames also ``33 * N`` Zeilen.

    Raises:
        ValueError: Wenn das Video nicht geöffnet werden kann.
    """
    model_path = _ensure_model()

    cap = cv2.VideoCapture(str(video_path))

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if not cap.isOpened():
        raise ValueError(f"Video konnte nicht geöffnet werden: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps <= 0:  # 0, None, NaN
        fps = FPS_FALLBACK

    landmark_names: list[str] = [lm.name for lm in mp.tasks.vision.PoseLandmark]

    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=RunningMode.VIDEO,
        num_poses=NUM_POSES,
        min_pose_detection_confidence=MIN_POSE_DETECTION_CONFIDENCE,
        min_pose_presence_confidence=MIN_POSE_PRESENCE_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    )

    rows: list[dict[str, Any]] = []

    try:
        with PoseLandmarker.create_from_options(options) as landmarker:
            frame_idx = 0
            prev_ts_ms = -1
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break

                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

                timestamp_ms = int(round(frame_idx * 1000.0 / fps))
                if timestamp_ms <= prev_ts_ms:
                    timestamp_ms = prev_ts_ms + 1
                prev_ts_ms = timestamp_ms

                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                if result.pose_landmarks:
                    pose = result.pose_landmarks[0]
                    for landmark_id, landmark in enumerate(pose):
                        rows.append(
                            _landmark_row(
                                frame_idx,
                                landmark_id,
                                landmark_names[landmark_id],
                                landmark,
                            )
                        )
                else:
                    for landmark_id in range(NUM_LANDMARKS):
                        rows.append(
                            _landmark_row(
                                frame_idx,
                                landmark_id,
                                landmark_names[landmark_id],
                                None,
                            )
                        )

                if progress_callback is not None:
                    progress_callback(frame_idx + 1, total_frames)

                frame_idx += 1
    finally:
        cap.release()

    return pd.DataFrame(rows, columns=KEYPOINT_COLUMNS)
