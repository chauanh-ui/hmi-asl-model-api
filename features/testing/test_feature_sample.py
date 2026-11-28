import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from features import feature_extraction
from features import feature_sample
from features.handmarker import DirectHandLandmarker


class StaticImageExtractionTests(unittest.TestCase):
    def setUp(self):
        fixture_path = Path(__file__).parent / "fixtures" / "A_example.json"
        payload = json.loads(fixture_path.read_text(encoding="utf-8"))
        self.landmarks = np.asarray(payload["landmarks"], dtype=float)
        self.image = np.zeros((100, 100, 3), dtype=np.uint8)

    @patch("features.feature_sample._get_hand_landmarker")
    @patch("features.feature_sample.cv2.imread")
    def test_extract_from_image_uses_xy_landmarks(self, read_image, get_landmarker):
        get_landmarker.return_value.return_value = (
            self.landmarks,
            0.9,
            100,
            100,
        )
        read_image.return_value = self.image

        with patch(
            "features.feature_sample.feature_extraction.preprocess_hand",
            wraps=feature_extraction.preprocess_hand,
        ) as preprocess_hand:
            features = feature_sample.extract_from_image("hand.jpg")

        self.assertEqual(preprocess_hand.call_args.args[0].shape, (21, 2))
        xy_landmarks = self.landmarks[:, :2]
        normalized = feature_extraction.preprocess_hand(xy_landmarks, 100, 100)
        expected = feature_extraction.extract_static_phonological_features(normalized)
        self.assertEqual(features.shape, (44,))
        np.testing.assert_allclose(features, expected)

    @patch("features.feature_sample._get_hand_landmarker")
    @patch("features.feature_sample.cv2.imread")
    def test_extract_from_image_returns_none_when_no_hand_is_detected(
        self, read_image, get_landmarker
    ):
        read_image.return_value = self.image
        get_landmarker.return_value.return_value = None

        self.assertIsNone(feature_sample.extract_from_image("empty.jpg"))

    @patch("features.feature_sample.cv2.imread")
    def test_extract_from_image_returns_none_when_image_cannot_be_read(self, read_image):
        read_image.return_value = None

        self.assertIsNone(feature_sample.extract_from_image("missing.jpg"))

    @patch("features.feature_sample._get_hand_landmarker")
    @patch("features.feature_sample.cv2.imread")
    def test_extract_from_image_with_debug_returns_enhanced_hand_crop(
        self, read_image, get_landmarker
    ):
        detection = (self.landmarks, 0.9, 100, 100)
        landmarker = get_landmarker.return_value
        landmarker.return_value = detection
        landmarker.crop_from_landmarks.return_value = self.image
        read_image.return_value = self.image

        features, debug_crop = feature_sample.extract_from_image_with_debug("hand.jpg")

        self.assertEqual(features.shape, (44,))
        self.assertEqual(debug_crop.shape, self.image.shape)
        landmarker.crop_from_landmarks.assert_called_once()

    def test_landmarker_retries_with_enhanced_image_after_miss(self):
        landmarker = DirectHandLandmarker.__new__(DirectHandLandmarker)
        landmarker.pad_ratio = 0.25
        landmarker.size = 100
        landmarks = np.full((21, 3), 50.0)
        outcomes = [(None, 0.0), (None, 0.0), (landmarks, 0.9), (None, 0.0)]

        with patch(
            "features.handmarker.enhance", side_effect=lambda image: image
        ) as enhance:
            with patch.object(landmarker, "_run", side_effect=outcomes):
                detection = landmarker(self.image)

        self.assertIsNotNone(detection)
        self.assertEqual(detection[0].shape, (21, 3))
        enhance.assert_called_once()

    def test_crop_from_landmarks_returns_a_square_crop(self):
        landmarker = DirectHandLandmarker.__new__(DirectHandLandmarker)
        landmarker.pad_ratio = 0.25
        landmarks = np.zeros((21, 3))
        landmarks[:, 0] = np.linspace(0.4, 0.6, 21)
        landmarks[:, 1] = np.linspace(0.3, 0.7, 21)
        landmarks[0, :2] = (0.5, 0.85)
        landmarks[9, :2] = (0.5, 0.2)

        crop = landmarker.crop_from_landmarks(self.image, landmarks)

        self.assertGreater(crop.size, 0)
        self.assertEqual(crop.shape[0], crop.shape[1])
        self.assertTrue(np.any(crop[:, :, 1] > 0))


if __name__ == "__main__":
    unittest.main()
