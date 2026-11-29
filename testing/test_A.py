"""Run signed feature error detection for the landmark request example."""

import argparse
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import mediapipe as mp
import numpy as np
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from errors.error_detection_static import (
    FEATURE_COUNT,
    FEATURES,
    PAIR_CONFUSION_SCORE_CAP,
    detect_pair_confusion,
    main as detect_feature_errors,
)
from dataset.ASL_Hg_templates_pair_features import PAIR_FEATURES
from features import feature_extraction as fe
from testing.extract_features_aslhg import (
    FEATURE_NAMES,
    _load_confusion_pairs,
    build_pair_features,
    build_letter_templates,
    extract_feature_groups,
    summarize_person_letter_features,
)
from testing.extract_landmark import canonicalize_handedness

REQUEST_PATH = ROOT / "integration" / "onnx_example_request.json"
LANDMARK_DATASET_PATH = ROOT / "dataset" / "ASL_Hg_landmarks.npz"
IMAGE_PATH = ROOT / "testing" / "image_asl" / "E1614.jpg"


def _features_from_landmarks(landmarks, width, height, handedness):
    features = fe.extract_static_features_from_landmarks(
        landmarks, width, height, handedness
    )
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
    handedness = request.get("handedness")
    if handedness not in ("Left", "Right"):
        raise ValueError("request handedness must be Left or Right")

    features = _features_from_landmarks(landmarks, width, height, handedness)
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
    if (
        not detection.multi_handedness
        or not detection.multi_handedness[0].classification
    ):
        raise ValueError(f"Handedness unavailable for image: {image_path}")

    handedness = detection.multi_handedness[0].classification[0]
    if (
        handedness.label not in ("Left", "Right")
        or not np.isfinite(handedness.score)
        or handedness.score < 0.5
    ):
        raise ValueError(f"Handedness confidence too low for image: {image_path}")

    landmarks = np.asarray(
        [
            [point.x, point.y, point.z]
            for point in detection.multi_hand_landmarks[0].landmark
        ],
        dtype=float,
    )
    if landmarks.shape != (21, 3) or not np.isfinite(landmarks).all():
        raise ValueError("Image hand landmarks must be a finite (21, 3) array")
    return landmarks, width, height, handedness.label, float(handedness.score)


def _confusion_template_labels(target):
    labels = {target}
    for pair, feature_names in PAIR_FEATURES.items():
        if target in pair and feature_names:
            labels.update(letter for letter in pair if letter != target)
    return labels


def _build_target_templates(dataset_path, target_labels):
    """Build templates and thresholds for a target and its confusable labels."""
    target_labels = {str(label).strip().upper() for label in target_labels}
    with np.load(dataset_path, allow_pickle=False) as dataset:
        required = {"landmarks_normalized", "person", "letter"}
        missing = required - set(dataset.files)
        if missing:
            raise ValueError(
                f"Landmark dataset is missing arrays: {', '.join(sorted(missing))}"
            )

        letters = dataset["letter"].astype(str)
        people = dataset["person"].astype(str)
        missing_labels = target_labels - set(letters.tolist())
        if missing_labels:
            raise ValueError(
                f"No training landmarks found for targets "
                f"{sorted(missing_labels)!r}"
            )
        selected = np.isin(letters, tuple(target_labels))
        landmarks = dataset["landmarks_normalized"][selected]
        target_people = people[selected]
        selected_letters = letters[selected]

    handshape, orientation = extract_feature_groups(landmarks)
    features = np.concatenate((handshape, orientation), axis=1)
    summaries = summarize_person_letter_features(
        features,
        target_people,
        selected_letters,
    )
    template_data = build_letter_templates(
        summaries["person_medians"],
        summaries["within_person_mad"],
        summaries["letters"],
        summaries["people"],
    )
    return {
        str(letter): (
            template_data["templates"][index],
            template_data["thresholds"][index],
        )
        for index, letter in enumerate(summaries["letters"])
    }


def _detect_with_pair_confusion(features, target, templates):
    template, thresholds = templates[target]
    result = detect_feature_errors(
        features,
        target,
        {target: template},
        thresholds=thresholds,
    )
    result["confusion"] = detect_pair_confusion(features, target, templates)
    if result["confusion"] is not None:
        result["score"] = min(result["score"], PAIR_CONFUSION_SCORE_CAP)
    return result


def run_pipeline(request_path=REQUEST_PATH, dataset_path=LANDMARK_DATASET_PATH):
    request, features = _extract_request_features(request_path)
    target = request.get("target_label")
    if not isinstance(target, str) or not target:
        raise ValueError("request target_label must be a non-empty string")
    target = target.strip().upper()
    templates = _build_target_templates(
        dataset_path, _confusion_template_labels(target)
    )
    return _detect_with_pair_confusion(features, target, templates)


def run_image_pipeline(image_path, target=None, dataset_path=LANDMARK_DATASET_PATH):
    image_path = Path(image_path)
    landmarks, width, height, handedness, handedness_score = _extract_image_landmarks(
        image_path
    )
    features = _features_from_landmarks(landmarks, width, height, handedness)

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

    templates = _build_target_templates(
        dataset_path, _confusion_template_labels(target)
    )
    result = _detect_with_pair_confusion(features, target, templates)
    result["input"] = {
        "type": "image",
        "path": str(image_path),
        "handedness": handedness,
        "canonical_handedness": "Right",
        "handedness_confidence": round(handedness_score, 4),
    }
    return result


class ErrorPipelineTests(unittest.TestCase):
    def test_pair_candidates_include_dataset_and_curated_pairs(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            confusion_path = Path(temp_dir) / "confusion_pairs.csv"
            confusion_path.write_text("pair\nB/Z\n", encoding="utf-8")

            pairs = _load_confusion_pairs(confusion_path)

        self.assertIn(("B", "Z"), pairs)
        self.assertIn(("A", "M"), pairs)

    def test_pair_features_require_gap_at_least_one_and_a_half_thresholds(self):
        templates = np.zeros((2, len(FEATURE_NAMES)))
        thresholds = np.ones_like(templates)
        templates[1, 0] = 1.5
        templates[1, 1] = 1.49

        pair_features = build_pair_features(
            ("A", "M"), templates, thresholds, (("A", "M"),)
        )

        self.assertEqual(pair_features[("A", "M")], (FEATURE_NAMES[0],))

    def test_request_and_image_pipelines_report_pair_confusion(self):
        target_features = np.zeros(FEATURE_COUNT)
        other_template = np.zeros(FEATURE_COUNT)
        pair_feature_indices = [
            index
            for index in range(FEATURE_COUNT)
            if FEATURES[index]["feature"] in PAIR_FEATURES[("A", "M")]
        ]
        other_template[pair_feature_indices] = 0.2
        target_thresholds = np.full(FEATURE_COUNT, 0.2)
        templates = {
            "A": (target_features, target_thresholds),
            "M": (other_template, target_thresholds),
        }
        expected_confusion = {
            "looks_like": "M",
            "confidence": "high",
            "discriminating_features": list(PAIR_FEATURES[("A", "M")]),
        }
        patched = __name__

        with patch(
            f"{patched}._extract_request_features",
            return_value=({"target_label": "A"}, other_template),
        ), patch(f"{patched}._build_target_templates", return_value=templates):
            request_result = run_pipeline()

        with patch(
            f"{patched}._extract_image_landmarks",
            return_value=(np.zeros((21, 3)), 640, 480, "Right", 0.99),
        ), patch(
            f"{patched}._features_from_landmarks", return_value=other_template
        ), patch(
            f"{patched}._build_target_templates", return_value=templates
        ):
            image_result = run_image_pipeline("A_sample.jpg", target="A")

        self.assertEqual(request_result["confusion"], expected_confusion)
        self.assertEqual(request_result["score"], PAIR_CONFUSION_SCORE_CAP)
        self.assertEqual(image_result["confusion"], expected_confusion)
        self.assertEqual(image_result["score"], PAIR_CONFUSION_SCORE_CAP)

    def test_request_handedness_corrects_orientation_before_feature_extraction(self):
        request, features = _extract_request_features(REQUEST_PATH)
        landmarks = np.asarray(request["landmarks"], dtype=float)
        right_features = _features_from_landmarks(
            landmarks,
            request["image_width"],
            request["image_height"],
            "Right",
        )

        self.assertEqual(request["handedness"], "Left")
        self.assertGreater(features[42], 0.9)
        self.assertLess(right_features[42], -0.9)

    def test_api_feature_extraction_matches_the_json_pipeline(self):
        from api.main import Features, LandmarkRequest

        request, expected_features = _extract_request_features(REQUEST_PATH)
        payload = LandmarkRequest(**request)

        np.testing.assert_allclose(Features.feature_extract(payload), expected_features)

        without_handedness = dict(request)
        without_handedness.pop("handedness")
        with self.assertRaises(ValidationError):
            LandmarkRequest(**without_handedness)

    def test_api_prediction_canonicalizes_before_classifier_features(self):
        import threading

        from api.main import Engine, LandmarkRequest

        request, _ = _extract_request_features(REQUEST_PATH)
        payload = LandmarkRequest(**request)
        observed = {}

        def feature_builder(landmarks, width, height):
            observed["landmarks"] = np.asarray(landmarks)
            return np.zeros((96, 96, 3), dtype=np.float32)

        class StubClassifier:
            def predict_proba(self, _features):
                return np.asarray([[0.99, 0.01]])

        engine = Engine.__new__(Engine)
        engine.feature_builder = feature_builder
        engine.classifier = StubClassifier()
        engine.labels = np.asarray(["A", "B"])
        engine.targets = ["A"]
        engine.threshold = 0.5
        engine.lock = threading.Lock()
        engine.version = "test"
        engine.feature_version = "test"

        result = engine.landmarks(payload)

        expected = fe.canonicalize_handedness(request["landmarks"], "Left")
        np.testing.assert_allclose(observed["landmarks"], expected)
        self.assertEqual(result.predicted_label, "A")

    def test_api_error_detection_uses_aslhg_threshold_templates(self):
        from api.main import Error

        feature_names = np.asarray(
            [FEATURES[index]["feature"] for index in range(FEATURE_COUNT)]
        )
        features = np.zeros(FEATURE_COUNT)
        features[42] = 0.5
        templates = np.zeros((1, FEATURE_COUNT))
        thresholds = np.full((1, FEATURE_COUNT), 0.1)

        with tempfile.TemporaryDirectory() as temp_dir:
            template_path = Path(temp_dir) / "thresholds.npz"
            np.savez(
                template_path,
                letters=np.asarray(["A"]),
                templates=templates,
                thresholds=thresholds,
                feature_names=feature_names,
            )
            with patch.dict(os.environ, {"AI_ERROR_TEMPLATE_DATA": str(template_path)}):
                result = Error.error_detection(features, "a")

        orientation = result["components"]["orientation"]["deviations"][2]
        self.assertEqual(orientation["signed_deviation"], 5.0)
        self.assertEqual(orientation["direction"], "excess")
        self.assertIsNone(result["confusion"])

    def test_api_error_detection_uses_default_template_path_when_unset(self):
        from api.main import Error

        feature_names = np.asarray(
            [FEATURES[index]["feature"] for index in range(FEATURE_COUNT)]
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            template_path = Path(temp_dir) / "thresholds.npz"
            np.savez(
                template_path,
                letters=np.asarray(["A"]),
                templates=np.zeros((1, FEATURE_COUNT)),
                thresholds=np.full((1, FEATURE_COUNT), 0.1),
                feature_names=feature_names,
            )
            with patch("api.main.DEFAULT_ERROR_TEMPLATE_PATH", template_path):
                with patch.dict(os.environ, {"AI_ERROR_TEMPLATE_DATA": ""}):
                    result = Error.error_detection(np.zeros(FEATURE_COUNT), "A")

        self.assertEqual(result["score"], 100.0)
        self.assertIsNone(result["confusion"])

    def test_api_error_detection_penalizes_a_hand_closer_to_a_confusable_letter(self):
        from api.main import Error

        feature_indices = [
            index
            for index in range(FEATURE_COUNT)
            if FEATURES[index]["feature"] in PAIR_FEATURES[("A", "M")]
        ]
        features = np.zeros(FEATURE_COUNT)
        templates = np.zeros((2, FEATURE_COUNT))
        templates[1, feature_indices] = 0.2
        features[feature_indices] = 0.2
        thresholds = np.full((2, FEATURE_COUNT), 0.2)
        feature_names = np.asarray(
            [FEATURES[index]["feature"] for index in range(FEATURE_COUNT)]
        )
        baseline = detect_feature_errors(
            features,
            "A",
            {"A": templates[0]},
            thresholds=thresholds[0],
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            template_path = Path(temp_dir) / "thresholds.npz"
            np.savez(
                template_path,
                letters=np.asarray(["A", "M"]),
                templates=templates,
                thresholds=thresholds,
                feature_names=feature_names,
            )
            with patch.dict(os.environ, {"AI_ERROR_TEMPLATE_DATA": str(template_path)}):
                result = Error.error_detection(features, "A")

        self.assertGreater(baseline["score"], 40)
        self.assertEqual(result["score"], 40)
        self.assertEqual(
            result["confusion"],
            {
                "looks_like": "M",
                "confidence": "high",
                "discriminating_features": list(PAIR_FEATURES[("A", "M")]),
            },
        )

    def test_api_error_detection_keeps_legacy_mean_std_templates(self):
        from api.main import Error

        with tempfile.TemporaryDirectory() as temp_dir:
            template_path = Path(temp_dir) / "mean_std.npz"
            np.savez(
                template_path,
                labels=np.asarray(["A"]),
                means=np.zeros((1, FEATURE_COUNT)),
                stds=np.ones((1, FEATURE_COUNT)),
            )
            with patch.dict(os.environ, {"AI_ERROR_TEMPLATE_DATA": str(template_path)}):
                result = Error.error_detection(np.zeros(FEATURE_COUNT), "a")

        self.assertEqual(result["score"], 100.0)
        self.assertNotIn("target_label", result)

    def test_left_handedness_is_mirrored_to_canonical_right(self):
        landmarks = np.arange(63, dtype=float).reshape(21, 3)
        right = canonicalize_handedness(landmarks, "Right")
        left = canonicalize_handedness(landmarks, "Left")

        np.testing.assert_allclose(left[:, 0], -right[:, 0])
        np.testing.assert_array_equal(left[:, 1:], right[:, 1:])

    def test_existing_standard_deviation_mode_keeps_its_output(self):
        result = detect_feature_errors(
            np.zeros(FEATURE_COUNT),
            "A",
            {"A": (np.zeros(FEATURE_COUNT), np.ones(FEATURE_COUNT))},
        )

        self.assertEqual(set(result["components"]), {"handshape", "orientation"})
        self.assertEqual(result["score"], 100.0)
        self.assertNotIn("target_label", result)

    def test_handshape_caps_total_score_in_both_template_modes(self):
        features = np.zeros(FEATURE_COUNT)
        features[:40] = 0.24
        reference = np.zeros(FEATURE_COUNT)
        normalizer = np.full(FEATURE_COUNT, 0.1)

        cases = (
            ("thresholds", {"A": reference}, normalizer),
            ("standard_deviation", {"A": (reference, normalizer)}, None),
        )
        for mode, templates, thresholds in cases:
            with self.subTest(mode=mode):
                result = detect_feature_errors(
                    features,
                    "A",
                    templates,
                    thresholds=thresholds,
                )
                self.assertEqual(result["components"]["handshape"]["score"], 40.0)
                self.assertEqual(result["components"]["orientation"]["score"], 100.0)
                self.assertEqual(result["score"], 55.0)

        orientation_only = detect_feature_errors(
            features,
            "A",
            {"A": reference},
            use=("orientation",),
            thresholds=normalizer,
        )
        self.assertEqual(orientation_only["score"], 100.0)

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
            image_path=args.image, target="E", dataset_path=args.dataset
        )
    else:
        result = run_pipeline(args.request, args.dataset)

    with args.output.open("w", encoding="utf-8") as output_file:
        json.dump(result, output_file, ensure_ascii=False, indent=2)
    print(f"Saved result to {args.output}")


if __name__ == "__main__":
    main()
