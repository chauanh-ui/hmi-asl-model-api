import unittest
from types import SimpleNamespace

import numpy as np

from features import feature_extraction as fe


def make_hand_landmarks():
    landmarks_xy = np.asarray(
        [
            [0.0, 0.0],
            [-0.35, 0.15],
            [-0.55, 0.35],
            [-0.65, 0.55],
            [-0.75, 0.75],
            [-1.0, 1.0],
            [-1.1, 1.35],
            [-1.2, 1.7],
            [-1.3, 2.05],
            [0.0, 1.0],
            [0.0, 1.4],
            [0.0, 1.8],
            [0.0, 2.2],
            [0.45, 0.95],
            [0.55, 1.25],
            [0.65, 1.55],
            [0.75, 1.85],
            [1.0, 0.8],
            [1.2, 1.05],
            [1.35, 1.3],
            [1.5, 1.55],
        ],
        dtype=float,
    )
    return np.column_stack((landmarks_xy, np.zeros(len(landmarks_xy))))


"""
kiểm tra:
- 25 feature góc.
- 15 feature khoảng cách.
- Tổng cộng 40 feature handshape.
- Giá trị đầu ra không chứa NaN hoặc Inf.
- Thứ tự ghép feature là angles trước, distances sau.
"""


class HandshapeFeatureTests(unittest.TestCase):
    def setUp(self):
        self.landmarks = make_hand_landmarks()

    def test_extracts_25_angles_and_15_distances(self):
        frames = np.stack(
            (
                self.landmarks,
                self.landmarks * 1.5 + np.asarray([3.0, -2.0, 0.0]),
            )
        )
        frames_xy = frames[:, :, :2]
        angles = fe.calc_angles_per_frame(frames_xy)
        distances = fe.calc_distance_per_frame(frames_xy)
        features = fe.get_handshape_features(SimpleNamespace(landmarks=frames))

        self.assertEqual(angles.shape, (2, 25))
        self.assertEqual(distances.shape, (2, 15))
        self.assertEqual(features.shape, (2, 40))
        self.assertTrue(np.isfinite(features).all())
        np.testing.assert_allclose(
            features, np.concatenate((angles, distances), axis=1)
        )

    """
    Translation invariance: dịch chuyển toàn bộ bàn tay không làm thay đổi feature.
    Scale invariance: phóng to hoặc thu nhỏ đồng đều không làm thay đổi feature.
    """

    def test_handshape_features_ignore_translation_and_uniform_scale(self):
        frames = np.stack(
            (
                self.landmarks,
                self.landmarks * 2.5 + np.asarray([8.0, -4.0, 0.0]),
            )
        )
        features = fe.get_handshape_features(SimpleNamespace(landmarks=frames))

        np.testing.assert_allclose(features[0], features[1], atol=1e-12)


class OrientationFeatureTests(unittest.TestCase):
    def setUp(self):
        self.landmarks = make_hand_landmarks()

    def test_extracts_four_orientation_features_with_expected_axes(self):
        payload = SimpleNamespace(landmarks=self.landmarks)

        features = fe.get_orientation_features(payload)

        self.assertEqual(features.shape, (1, 4))
        expected_horizontal = np.asarray([2.0, -0.2]) / np.linalg.norm([2.0, -0.2])
        np.testing.assert_allclose(
            features[0], [0.0, -1.0, *expected_horizontal], atol=1e-12
        )

    def test_orientation_is_invariant_to_translation_scale_and_hand_side(self):
        frames = np.stack(
            (
                self.landmarks,
                self.landmarks * 3.0 + np.asarray([-5.0, 7.0, 0.0]),
            )
        )

        right_features = fe.get_orientation_features(SimpleNamespace(landmarks=frames))
        left_features = fe.calc_hand_orientation_2d(frames[:, :, :2], is_left=True)

        np.testing.assert_allclose(right_features[0], right_features[1], atol=1e-12)
        np.testing.assert_allclose(right_features, left_features, atol=1e-12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
