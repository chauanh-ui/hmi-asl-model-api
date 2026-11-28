import unittest

import numpy as np

from testing.extract_features_aslhg import (
    FEATURE_NAMES,
    build_letter_templates,
    summarize_person_letter_features,
)


class AslHgTemplateTests(unittest.TestCase):
    def setUp(self):
        samples = []
        people = []
        letters = []
        for letter_index, letter in enumerate(("A", "B")):
            for person_index in range(10):
                for image_offset in (0.0, 2.0, 10.0):
                    feature = np.zeros(44, dtype=np.float64)
                    feature[0] = person_index * 0.1 + letter_index + image_offset
                    feature[1] = person_index * 0.1 + letter_index + image_offset / 2
                    feature[40] = person_index * 0.02 + image_offset / 100
                    samples.append(feature)
                    people.append(f"P{person_index + 1}")
                    letters.append(letter)
        self.features = np.asarray(samples)
        self.people = np.asarray(people)
        self.letters = np.asarray(letters)

    def test_summarizes_images_by_person_and_letter_with_mad_noise(self):
        summaries = summarize_person_letter_features(
            self.features, self.people, self.letters
        )

        self.assertEqual(summaries["person_medians"].shape, (2, 10, 44))
        self.assertEqual(summaries["within_person_mad"].shape, (2, 10, 44))
        self.assertTrue(np.all(summaries["sample_counts"] == 3))
        np.testing.assert_allclose(summaries["person_medians"][0, 0, :2], [2.0, 1.0])
        np.testing.assert_allclose(summaries["within_person_mad"][0, 0, :2], [2.0, 1.0])

    def test_builds_median_templates_and_fixed_feature_thresholds(self):
        summaries = summarize_person_letter_features(
            self.features, self.people, self.letters
        )
        result = build_letter_templates(
            summaries["person_medians"],
            summaries["within_person_mad"],
            summaries["letters"],
            summaries["people"],
        )

        self.assertEqual(result["templates"].shape, (2, 44))
        np.testing.assert_allclose(result["templates"][0, 0], 2.45)
        self.assertEqual(
            result["feature_roles"][0, FEATURE_NAMES.index("thumb_ip_angle")],
            "primary",
        )
        self.assertEqual(
            result["feature_roles"][1, FEATURE_NAMES.index("thumb_ip_angle")],
            "auxiliary",
        )
        self.assertGreater(
            result["thresholds"][0, 40],
            result["thresholds"][0, FEATURE_NAMES.index("index_pip_angle")],
        )
        self.assertTrue(np.isfinite(result["thresholds"]).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
