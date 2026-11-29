"""Build HELLO templates from dataset videos and score the published replay."""

import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ai.gesturesign_features import landmarks as lm
from errors.error_detection_dynamic import (
    SCHEMA_VERSION_V2,
    detect_errors,
    load_templates,
)
from errors.feature_sample import (
    build_dynamic_templates,
    make_feature_sample,
    save_templates,
)

VIDEO_DIR = ROOT / "dataset" / "HELLO"
REPLAY_PATH = ROOT / "integration" / "gesturesign_hello_replay.json"
OUTPUT_PATH = Path(__file__).resolve().parent / "error_detection_output.json"
TEMPLATE_PATH = Path(__file__).resolve().parent / "hello_template_v2.npz"
TEMPLATE_METADATA_PATH = Path(__file__).resolve().parent / "hello_template_metadata.json"
TARGET_FRAMES = 32


def _copy_landmarks(destination, source, start, count):
    if source is None:
        return
    if len(source.landmark) != count:
        raise ValueError(
            f"Expected {count} landmarks at offset {start}, "
            f"received {len(source.landmark)}"
        )
    for index, point in enumerate(source.landmark):
        destination[start + index] = (point.x, point.y, point.z)


def _extract_video_landmarks(video_path):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise OSError(f"Could not open video: {video_path}")

    width = float(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = float(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(width) or width <= 0 or not np.isfinite(height) or height <= 0:
        capture.release()
        raise ValueError(f"Invalid video dimensions for {video_path}")
    if not np.isfinite(fps) or fps <= 0:
        capture.release()
        raise ValueError(f"Invalid video FPS for {video_path}")

    frames = []
    try:
        with mp.solutions.holistic.Holistic(model_complexity=2) as holistic:
            while True:
                success, image = capture.read()
                if not success:
                    break

                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                result = holistic.process(rgb_image)
                frame = np.full((lm.N_POINTS, 3), np.nan, dtype=np.float32)
                _copy_landmarks(frame, result.face_landmarks, lm.FACE_START, lm.N_FACE)
                _copy_landmarks(
                    frame, result.left_hand_landmarks, lm.LEFT_HAND_START, lm.N_HAND
                )
                _copy_landmarks(
                    frame, result.pose_landmarks, lm.POSE_START, lm.N_POSE
                )
                _copy_landmarks(
                    frame, result.right_hand_landmarks, lm.RIGHT_HAND_START, lm.N_HAND
                )
                frames.append(frame)
    finally:
        capture.release()

    if not frames:
        raise ValueError(f"No frames were decoded from {video_path}")
    return np.stack(frames), fps, width, height


def _replay_landmarks(replay):
    points = replay.get("points")
    clips = replay.get("clips")
    if not isinstance(points, list) or not isinstance(clips, list) or not clips:
        raise ValueError("Replay JSON must contain a points list and at least one clip")

    clip = clips[0]
    samples = clip.get("frames")
    if not isinstance(samples, list) or not samples:
        raise ValueError("Replay clip must contain at least one frame")

    frames = []
    for frame_index, sample in enumerate(samples):
        if len(sample) != len(points) * 2:
            raise ValueError(
                f"Replay frame {frame_index} has {len(sample)} values; "
                f"expected {len(points) * 2}"
            )
        frame = np.full((lm.N_POINTS, 3), np.nan, dtype=np.float32)
        for point_index, (x, y) in zip(points, zip(sample[::2], sample[1::2])):
            if not isinstance(point_index, int) or not 0 <= point_index < lm.N_POINTS:
                raise ValueError(f"Replay contains invalid landmark index: {point_index}")
            if x is not None and y is not None:
                frame[point_index] = (float(x), float(y), 0.0)
        frames.append(frame)
    return np.stack(frames), clip


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _detect_replay(frames, clip, templates, image_width, image_height):
    sample = make_feature_sample(
        frames,
        fps=float(clip["fps"]),
        label=str(clip.get("sign", "HELLO")).upper(),
        signer_id=str(clip.get("id", "replay")),
        target_frames=TARGET_FRAMES,
        image_width=image_width,
        image_height=image_height,
        schema_version=SCHEMA_VERSION_V2,
    )
    target = sample["label"]
    return {
        "all_components": detect_errors(sample, target, templates),
        "without_movement_and_duration": detect_errors(
            sample,
            target,
            templates,
            use=("handshape", "orientation", "location"),
        ),
    }


def _hello_video_paths():
    return sorted(
        path
        for path in VIDEO_DIR.glob("*")
        if path.is_file() and path.suffix.lower() == ".avi"
    )


def _read_video_dimensions(video_paths):
    dimensions = []
    for video_path in video_paths:
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            capture.release()
            raise OSError(f"Could not open video: {video_path}")
        try:
            width = float(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = float(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        finally:
            capture.release()
        if not np.isfinite(width) or width <= 0 or not np.isfinite(height) or height <= 0:
            raise ValueError(f"Invalid video dimensions for {video_path}")
        dimensions.append((width, height))
    return dimensions


def _save_template_metadata(video_dimensions):
    TEMPLATE_METADATA_PATH.write_text(
        json.dumps(
            {"video_dimensions": _jsonable(video_dimensions)},
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def _load_training_dimensions(video_paths):
    if TEMPLATE_METADATA_PATH.is_file():
        metadata = json.loads(TEMPLATE_METADATA_PATH.read_text(encoding="utf-8"))
        dimensions = np.asarray(metadata.get("video_dimensions"), dtype=float)
    else:
        if not video_paths:
            raise FileNotFoundError(
                f"Template metadata is missing and no videos were found in {VIDEO_DIR}"
            )
        dimensions = np.asarray(_read_video_dimensions(video_paths), dtype=float)
        _save_template_metadata(dimensions)

    if (
        dimensions.ndim != 2
        or dimensions.shape[1] != 2
        or dimensions.shape[0] == 0
        or not np.isfinite(dimensions).all()
        or (dimensions <= 0).any()
    ):
        raise ValueError(f"Invalid video dimensions in {TEMPLATE_METADATA_PATH}")
    return dimensions


def main():
    video_paths = _hello_video_paths()
    if TEMPLATE_PATH.is_file():
        templates = load_templates(TEMPLATE_PATH)
        if int(templates["schema_version"]) != SCHEMA_VERSION_V2:
            raise ValueError(
                f"{TEMPLATE_PATH} must use feature schema v{SCHEMA_VERSION_V2}"
            )
        if int(templates["target_frames"]) != TARGET_FRAMES:
            raise ValueError(
                f"{TEMPLATE_PATH} must use target_frames={TARGET_FRAMES}"
            )
        if "HELLO" not in [str(label) for label in templates["labels"].tolist()]:
            raise ValueError(f"{TEMPLATE_PATH} does not contain a HELLO template")
    else:
        if not video_paths:
            raise FileNotFoundError(f"No AVI videos found in {VIDEO_DIR}")

        training_samples = []
        video_dimensions = []
        for video_path in video_paths:
            frames, fps, width, height = _extract_video_landmarks(video_path)
            video_dimensions.append((width, height))
            # Keep landmarks raw: feature extraction applies compute_anchor and _hand_local.
            training_samples.append(
                make_feature_sample(
                    frames,
                    fps=fps,
                    label="HELLO",
                    signer_id=video_path.stem,
                    target_frames=TARGET_FRAMES,
                    image_width=width,
                    image_height=height,
                    schema_version=SCHEMA_VERSION_V2,
                )
            )

        templates = build_dynamic_templates(
            training_samples,
            target_frames=TARGET_FRAMES,
            schema_version=SCHEMA_VERSION_V2,
        )
        save_templates(TEMPLATE_PATH, templates)
        _save_template_metadata(video_dimensions)

    training_dimensions = _load_training_dimensions(video_paths)

    replay = json.loads(REPLAY_PATH.read_text(encoding="utf-8-sig"))
    replay_frames, clip = _replay_landmarks(replay)
    median_width, median_height = np.median(training_dimensions, axis=0)
    detections = {
        "square_aspect_assumption": _detect_replay(
            replay_frames, clip, templates, 1.0, 1.0
        ),
        "median_training_video_dimensions": _detect_replay(
            replay_frames,
            clip,
            templates,
            float(median_width),
            float(median_height),
        ),
    }

    OUTPUT_PATH.write_text(
        json.dumps(
            _jsonable(detections),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"JSON output: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()