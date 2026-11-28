"""Run signed feature error detection for the landmark request example."""

import argparse
import json
import re
import sys
import unittest
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from errors.error_detection_static import FEATURE_COUNT, main as detect_feature_errors
from features import feature_extraction as fe
from testing.extract_features_aslhg import (
    build_letter_templates,
    extract_feature_groups,
    summarize_person_letter_features,
)

REQUEST_PATH = ROOT / "integration" / "onnx_example_request.json"
LANDMARK_DATASET_PATH = ROOT / "dataset" / "ASL_Hg_landmarks.npz"
IMAGE_PATH = ROOT / "testing" / "image_asl" / "m.png"


def _features_from_landmarks(landmarks, width, height):
    normalized_landmarks = fe.preprocess_hand(landmarks, width, height)
    features = fe.extract_static_phonological_features(normalized_landmarks)
    if features.shape != (FEATURE_COUNT,):
        raise RuntimeError(f"Expected {FEATURE_COUNT} features, got {features.shape}")
    return features


def _extract_request_features(request_path):
    with Path(request_path).open(encoding="utf-8") as request_file:
        request = json.load(request_file)

    if request.get("coordinate_space") != "mediapipe_image_normalized_v1":
        raise ValueError("Unsupported or missing landmark coordinate_space")
    landmarks = np.asarray(request.get("landmarks"), dtype=float)
    if landmarks.shape != (21, 3):
        raise ValueError("request landmarks must have shape (21, 3)")

    width = request.get("image_width")
    height = request.get("image_height")
    if not isinstance(width, int) or not isinstance(height, int):
        raise ValueError("request image_width and image_height must be integers")

    features = _features_from_landmarks(landmarks, width, height)
    return request, features


def _extract_image_landmarks(image_path):
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode image: {image_path}")

    height, width = image.shape[:2]
    landmarker = mp.solutions.hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.5,
    )
    try:
        detection = landmarker.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    finally:
        landmarker.close()
    if not detection.multi_hand_landmarks:
        raise ValueError(f"No hand detected in image: {image_path}")

    landmarks = np.asarray(
        [
            [point.x, point.y, point.z]
            for point in detection.multi_hand_landmarks[0].landmark
        ],
        dtype=float,
    )
    if landmarks.shape != (21, 3) or not np.isfinite(landmarks).all():
        raise ValueError("Image hand landmarks must be a finite (21, 3) array")
    return landmarks, width, height


def _build_target_template(dataset_path, target):
    """Build the target template and thresholds from normalized training landmarks."""
    with np.load(dataset_path, allow_pickle=False) as dataset:
        required = {"landmarks_normalized", "person", "letter"}
        missing = required - set(dataset.files)
        if missing:
            raise ValueError(
                f"Landmark dataset is missing arrays: {', '.join(sorted(missing))}"
            )

        letters = dataset["letter"].astype(str)
        people = dataset["person"].astype(str)
        target_mask = letters == target
        if not target_mask.any():
            raise ValueError(f"No training landmarks found for target {target!r}")
        landmarks = dataset["landmarks_normalized"][target_mask]
        target_people = people[target_mask]

    handshape, orientation = extract_feature_groups(landmarks)
    features = np.concatenate((handshape, orientation), axis=1)
    summaries = summarize_person_letter_features(
        features,
        target_people,
        np.full(len(features), target, dtype=str),
    )
    template_data = build_letter_templates(
        summaries["person_medians"],
        summaries["within_person_mad"],
        summaries["letters"],
        summaries["people"],
    )
    return template_data["templates"][0], template_data["thresholds"][0]


def run_pipeline(request_path=REQUEST_PATH, dataset_path=LANDMARK_DATASET_PATH):
    request, features = _extract_request_features(request_path)
    target = request.get("target_label")
    if not isinstance(target, str) or not target:
        raise ValueError("request target_label must be a non-empty string")
    template, thresholds = _build_target_template(dataset_path, target)
    return detect_feature_errors(
        features,
        target,
        {target: template},
        thresholds=thresholds,
    )


def run_image_pipeline(image_path, target=None, dataset_path=LANDMARK_DATASET_PATH):
    image_path = Path(image_path)
    landmarks, width, height = _extract_image_landmarks(image_path)
    features = _features_from_landmarks(landmarks, width, height)

    if target is None:
        match = re.match(r"^([A-Za-z])", image_path.stem)
        if match is None:
            raise ValueError(
                "Cannot infer target label from image filename; pass target explicitly"
            )
        target = match.group(1).upper()
    elif not isinstance(target, str) or not target.strip():
        raise ValueError("target must be a non-empty string")
    else:
        target = target.strip().upper()

    template, thresholds = _build_target_template(dataset_path, target)
    result = detect_feature_errors(
        features,
        target,
        {target: template},
        thresholds=thresholds,
    )
    result["input"] = {
        "type": "image",
        "path": str(image_path),
    }
    return result


class SignedDeviationTests(unittest.TestCase):
    def test_existing_standard_deviation_mode_keeps_its_output(self):
        result = detect_feature_errors(
            np.zeros(FEATURE_COUNT),
            "A",
            {"A": (np.zeros(FEATURE_COUNT), np.ones(FEATURE_COUNT))},
        )

        self.assertEqual(set(result["components"]), {"handshape", "orientation"})
        self.assertEqual(result["score"], 100.0)
        self.assertNotIn("target_label", result)

    def test_signed_deviation_is_preserved_and_grouped(self):
        features = np.zeros(FEATURE_COUNT)
        features[2] = 0.2
        features[40] = -0.5
        result = detect_feature_errors(
            features,
            "A",
            {"A": np.zeros(FEATURE_COUNT)},
            thresholds=np.full(FEATURE_COUNT, 0.1),
        )

        index_deviation = result["components"]["handshape"]["fingers"]["index"][
            "deviations"
        ][0]
        self.assertEqual(index_deviation["signed_deviation"], 2.0)
        self.assertEqual(index_deviation["direction"], "excess")
        self.assertEqual(index_deviation["sign"], 1)

        orientation_deviation = result["components"]["orientation"]["deviations"][0]
        self.assertEqual(orientation_deviation["signed_deviation"], -5.0)
        self.assertEqual(orientation_deviation["direction"], "deficit")
        self.assertEqual(orientation_deviation["sign"], -1)
        self.assertEqual(len(result["components"]["handshape"]["deviations"]), 40)
        self.assertEqual(len(result["components"]["orientation"]["deviations"]), 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image",
        type=Path,
        default=IMAGE_PATH,
        help="Image path, e.g. testing/image_asl/A1002.jpg",
    )
    # parser.add_argument(
    #     "--request",
    #     type=Path,
    #     default=REQUEST_PATH,
    #     help="Landmark JSON request used when --image is not supplied",
    # )
    parser.add_argument("--target", help="Target label; defaults to image filename")
    parser.add_argument("--dataset", type=Path, default=LANDMARK_DATASET_PATH)
    parser.add_argument("--output", type=Path, default=Path("pipeline_result.json"))
    args = parser.parse_args()

    if args.image:
        result = run_image_pipeline(
            image_path=args.image, target="M", dataset_path=args.dataset
        )
    else:
        result = run_pipeline(args.request, args.dataset)

    with args.output.open("w", encoding="utf-8") as output_file:
        json.dump(result, output_file, ensure_ascii=False, indent=2)
    print(f"Saved result to {args.output}")


if __name__ == "__main__":
    main()
