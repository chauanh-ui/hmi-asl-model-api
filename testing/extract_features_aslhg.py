"""Compute ASL_Hg handshape and orientation features from extracted landmarks."""

import argparse
import csv
import json
import sys
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from errors.handshape import HANDSHAPE_FEATURES
from errors.orientation import ORIENTATION_FEATURES
from features import feature_extraction as fe
from testing.alphabet_differnece import CONFUSABLE_PAIRS

REQUIRED_LANDMARK_KEY = "landmarks_normalized"
REQUIRED_METADATA_KEYS = ("person", "letter", "image")
OPTIONAL_METADATA_KEYS = ("confidence", "handedness", "image_path")
FEATURE_NAMES = tuple(
    HANDSHAPE_FEATURES[index]["feature"] for index in range(40)
) + tuple(ORIENTATION_FEATURES[index]["feature"] for index in range(4))

EXPECTED_IMAGES_PER_PERSON_LETTER = 100
EXPECTED_PEOPLE_PER_LETTER = 10
NOISE_FLOOR_PERCENTILE = 90.0
HANDSHAPE_K = 3.0
ORIENTATION_K = 4.0
HANDSHAPE_MIN_FLOOR = 0.02
ORIENTATION_MIN_FLOOR = 0.10
AUXILIARY_THRESHOLD_MULTIPLIER = 1.5
PAIR_FEATURE_MIN_GAP_OVER_THRESHOLD = 1.5

DEFAULT_PRIMARY_FEATURES = (
    "index_pip_angle",
    "middle_pip_angle",
    "ring_pip_angle",
    "pinky_pip_angle",
    "wrist_index_distance",
    "wrist_middle_distance",
    "wrist_pinky_distance",
)
THUMB_POSITION_FEATURES = (
    "thumb_ip_angle",
    "thumb_index_distance",
    "thumb_middle_distance",
    "thumb_ring_distance",
    "thumb_pinky_distance",
    "thumb_index_spread_angle",
)
FIST_AND_THUMB_FEATURES = (
    "thumb_ip_angle",
    "thumb_index_distance",
    "thumb_middle_distance",
    "thumb_ring_distance",
    "thumb_pinky_distance",
    "index_pip_angle",
    "middle_pip_angle",
    "ring_pip_angle",
    "pinky_pip_angle",
)
INDEX_MIDDLE_FEATURES = (
    "index_pip_angle",
    "middle_pip_angle",
    "index_pip_inner_angle",
    "middle_pip_inner_angle",
    "index_middle_angle",
    "index_middle_distance",
    "index_pinky_distance",
    "index_pinky_spread_angle",
)
LETTER_PRIMARY_FEATURES = {
    **{letter: FIST_AND_THUMB_FEATURES for letter in "ASE"},
    **{letter: THUMB_POSITION_FEATURES for letter in "MNT"},
    **{letter: INDEX_MIDDLE_FEATURES for letter in "UVR"},
}
CONFUSION_GROUPS = {
    "M/N/T": ("M", "N", "T", THUMB_POSITION_FEATURES),
    "U/V/R": ("U", "V", "R", INDEX_MIDDLE_FEATURES),
    "A/S/E": ("A", "S", "E", FIST_AND_THUMB_FEATURES),
}


def extract_feature_groups(normalized_landmarks):
    """Return handshape (40) and orientation (4) features for each sample."""
    landmarks = np.asarray(normalized_landmarks, dtype=np.float32)
    if landmarks.ndim != 3 or landmarks.shape[1:] != (21, 3):
        raise ValueError("landmarks must have shape (samples, 21, 3)")
    if not np.isfinite(landmarks).all():
        raise ValueError("landmarks must contain only finite values")

    sample_count = landmarks.shape[0]
    if sample_count == 0:
        return np.empty((0, 40), dtype=np.float32), np.empty((0, 4), dtype=np.float32)

    payload = SimpleNamespace(landmarks=landmarks)
    handshape = fe.get_handshape_features(payload)
    orientation = fe.get_orientation_features(payload)
    if handshape.shape != (sample_count, 40):
        raise RuntimeError(
            f"Expected handshape features with shape ({sample_count}, 40)"
        )
    if orientation.shape != (sample_count, 4):
        raise RuntimeError(
            f"Expected orientation features with shape ({sample_count}, 4)"
        )
    if not np.isfinite(handshape).all() or not np.isfinite(orientation).all():
        raise ValueError("feature extraction produced non-finite values")

    return handshape.astype(np.float32), orientation.astype(np.float32)


def extract_feature_dataset(input_path, output_path):
    """Load an ASL_Hg landmark NPZ, compute features, and save a training NPZ."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Landmark dataset not found: {input_path}")
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output paths must be different")

    with np.load(input_path, allow_pickle=False) as source:
        missing = [
            key
            for key in (REQUIRED_LANDMARK_KEY, *REQUIRED_METADATA_KEYS)
            if key not in source.files
        ]
        if missing:
            raise ValueError(f"Landmark dataset is missing required arrays: {missing}")

        landmarks = source[REQUIRED_LANDMARK_KEY]
        sample_count = len(landmarks) if landmarks.ndim else 0
        metadata = {}
        for key in REQUIRED_METADATA_KEYS:
            values = source[key]
            if values.ndim != 1 or len(values) != sample_count:
                raise ValueError(
                    f"Metadata array {key!r} must have shape ({sample_count},)"
                )
            metadata[key] = values.copy()

        for key in OPTIONAL_METADATA_KEYS:
            if key in source.files:
                values = source[key]
                if values.ndim != 1 or len(values) != sample_count:
                    raise ValueError(
                        f"Metadata array {key!r} must have shape ({sample_count},)"
                    )
                metadata[key] = values.copy()
        if "canonical_handedness" in source.files:
            metadata["canonical_handedness"] = source["canonical_handedness"].copy()

    handshape, orientation = extract_feature_groups(landmarks)
    features = np.concatenate((handshape, orientation), axis=1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as output_file:
        np.savez_compressed(
            output_file,
            X=features,
            y=metadata["letter"],
            handshape_features=handshape,
            orientation_features=orientation,
            **metadata,
        )

    print(f"Extracted features for {sample_count} samples: {output_path}")
    print(f"Feature shape: {features.shape} (40 handshape + 4 orientation)")
    return features


def summarize_person_letter_features(features, person_labels, letter_labels):
    """Reduce image features to per-person-letter medians and within-person MADs."""
    features = np.asarray(features, dtype=np.float64)
    people = np.asarray(person_labels, dtype=str)
    letters = np.asarray(letter_labels, dtype=str)
    if features.ndim != 2 or features.shape[1] != len(FEATURE_NAMES):
        raise ValueError(f"features must have shape (samples, {len(FEATURE_NAMES)})")
    if not np.isfinite(features).all():
        raise ValueError("features must contain only finite values")
    if people.ndim != 1 or letters.ndim != 1:
        raise ValueError("person and letter labels must be one-dimensional")
    if len(people) != len(features) or len(letters) != len(features):
        raise ValueError("feature and label counts must match")

    people_order = np.asarray(sorted(set(people.tolist())), dtype=str)
    letters_order = np.asarray(sorted(set(letters.tolist())), dtype=str)
    if len(people_order) != EXPECTED_PEOPLE_PER_LETTER:
        raise ValueError(
            f"Expected {EXPECTED_PEOPLE_PER_LETTER} people, found {len(people_order)}"
        )
    if not len(letters_order):
        raise ValueError("No letter labels found")

    person_medians = np.empty(
        (len(letters_order), len(people_order), len(FEATURE_NAMES)), dtype=np.float64
    )
    within_person_mad = np.empty_like(person_medians)
    sample_counts = np.zeros((len(letters_order), len(people_order)), dtype=np.int32)
    for letter_index, letter in enumerate(letters_order):
        for person_index, person in enumerate(people_order):
            samples = features[(letters == letter) & (people == person)]
            if not len(samples):
                raise ValueError(f"Missing samples for person {person}, letter {letter}")
            median = np.median(samples, axis=0)
            person_medians[letter_index, person_index] = median
            within_person_mad[letter_index, person_index] = np.median(
                np.abs(samples - median), axis=0
            )
            sample_counts[letter_index, person_index] = len(samples)

    return {
        "people": people_order,
        "letters": letters_order,
        "person_medians": person_medians,
        "within_person_mad": within_person_mad,
        "sample_counts": sample_counts,
    }


def build_letter_templates(person_medians, within_person_mad, letters, people):
    """Build per-letter templates and fixed thresholds from person-level summaries."""
    person_medians = np.asarray(person_medians, dtype=np.float64)
    within_person_mad = np.asarray(within_person_mad, dtype=np.float64)
    letters = np.asarray(letters, dtype=str)
    people = np.asarray(people, dtype=str)
    expected_shape = (len(letters), len(people), len(FEATURE_NAMES))
    if person_medians.shape != expected_shape:
        raise ValueError(f"person_medians must have shape {expected_shape}")
    if within_person_mad.shape != expected_shape:
        raise ValueError(f"within_person_mad must have shape {expected_shape}")
    if len(people) != EXPECTED_PEOPLE_PER_LETTER:
        raise ValueError(
            f"Expected {EXPECTED_PEOPLE_PER_LETTER} people per letter, found {len(people)}"
        )
    if not np.isfinite(person_medians).all() or not np.isfinite(within_person_mad).all():
        raise ValueError("person-level summaries must contain only finite values")

    templates = np.median(person_medians, axis=1)
    between_person_mad = np.median(
        np.abs(person_medians - templates[:, np.newaxis, :]), axis=1
    )
    noise_floor = np.percentile(
        within_person_mad, NOISE_FLOOR_PERCENTILE, axis=1
    )

    k_values = np.full(len(FEATURE_NAMES), HANDSHAPE_K, dtype=np.float64)
    minimum_floors = np.full(
        len(FEATURE_NAMES), HANDSHAPE_MIN_FLOOR, dtype=np.float64
    )
    k_values[40:] = ORIENTATION_K
    minimum_floors[40:] = ORIENTATION_MIN_FLOOR
    base_thresholds = np.maximum(
        np.maximum(
            k_values[np.newaxis, :] * between_person_mad,
            noise_floor,
        ),
        minimum_floors[np.newaxis, :],
    )

    feature_roles = np.full(
        (len(letters), len(FEATURE_NAMES)), "auxiliary", dtype="<U9"
    )
    feature_index = {name: index for index, name in enumerate(FEATURE_NAMES)}
    for letter_index, letter in enumerate(letters):
        primary_names = LETTER_PRIMARY_FEATURES.get(
            str(letter), DEFAULT_PRIMARY_FEATURES
        )
        unknown_names = set(primary_names) - set(feature_index)
        if unknown_names:
            raise RuntimeError(f"Unknown primary feature names: {sorted(unknown_names)}")
        for name in primary_names:
            feature_roles[letter_index, feature_index[name]] = "primary"

    role_multiplier = np.where(
        feature_roles == "primary", 1.0, AUXILIARY_THRESHOLD_MULTIPLIER
    )
    thresholds = base_thresholds * role_multiplier
    return {
        "templates": templates,
        "between_person_mad": between_person_mad,
        "noise_floor": noise_floor,
        "thresholds": thresholds,
        "feature_roles": feature_roles,
        "k_values": k_values,
        "minimum_floors": minimum_floors,
    }


def _write_template_reviews(output_path, summaries, template_data):
    template_review_path = output_path.with_name(
        f"{output_path.stem}_review.csv"
    )
    with template_review_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as review_file:
        fieldnames = (
            "letter",
            "feature",
            "role",
            "template_median",
            "between_person_mad",
            "noise_floor_p90",
            "threshold",
            "people",
            "min_images_per_person",
            "median_images_per_person",
            "expected_images_per_person",
        )
        writer = csv.DictWriter(review_file, fieldnames=fieldnames)
        writer.writeheader()
        for letter_index, letter in enumerate(summaries["letters"]):
            counts = summaries["sample_counts"][letter_index]
            for feature_index, feature_name in enumerate(FEATURE_NAMES):
                writer.writerow(
                    {
                        "letter": letter,
                        "feature": feature_name,
                        "role": template_data["feature_roles"][
                            letter_index, feature_index
                        ],
                        "template_median": template_data["templates"][
                            letter_index, feature_index
                        ],
                        "between_person_mad": template_data["between_person_mad"][
                            letter_index, feature_index
                        ],
                        "noise_floor_p90": template_data["noise_floor"][
                            letter_index, feature_index
                        ],
                        "threshold": template_data["thresholds"][
                            letter_index, feature_index
                        ],
                        "people": len(summaries["people"]),
                        "min_images_per_person": counts.min(),
                        "median_images_per_person": np.median(counts),
                        "expected_images_per_person": EXPECTED_IMAGES_PER_PERSON_LETTER,
                    }
                )

    confusion_review_path = output_path.with_name(
        f"{output_path.stem}_confusion_pairs.csv"
    )
    letter_index = {
        str(letter): index for index, letter in enumerate(summaries["letters"])
    }
    feature_index = {name: index for index, name in enumerate(FEATURE_NAMES)}
    with confusion_review_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as review_file:
        writer = csv.DictWriter(
            review_file,
            fieldnames=(
                "confusion_group",
                "pair",
                "feature",
                "first_template",
                "second_template",
                "absolute_gap",
                "larger_threshold",
                "gap_over_threshold",
            ),
        )
        writer.writeheader()
        for group_name, (first, second, third, names) in CONFUSION_GROUPS.items():
            for first_letter, second_letter in combinations(
                (first, second, third), 2
            ):
                if first_letter not in letter_index or second_letter not in letter_index:
                    continue
                first_index = letter_index[first_letter]
                second_index = letter_index[second_letter]
                for name in names:
                    index = feature_index[name]
                    first_value = template_data["templates"][first_index, index]
                    second_value = template_data["templates"][second_index, index]
                    gap = abs(first_value - second_value)
                    tolerance = max(
                        template_data["thresholds"][first_index, index],
                        template_data["thresholds"][second_index, index],
                    )
                    writer.writerow(
                        {
                            "confusion_group": group_name,
                            "pair": f"{first_letter}/{second_letter}",
                            "feature": name,
                            "first_template": first_value,
                            "second_template": second_value,
                            "absolute_gap": gap,
                            "larger_threshold": tolerance,
                            "gap_over_threshold": gap / max(tolerance, 1e-12),
                        }
                    )
    return template_review_path, confusion_review_path


def _load_confusion_pairs(confusion_review_path):
    """Combine dataset review pairs, curated pairs, and generated group pairs."""
    pairs = {tuple(sorted(pair)) for pair in CONFUSABLE_PAIRS}
    for group in CONFUSION_GROUPS.values():
        pairs.update(
            tuple(sorted(pair)) for pair in combinations(group[:3], 2)
        )

    confusion_review_path = Path(confusion_review_path)
    if confusion_review_path.is_file():
        with confusion_review_path.open(
            "r", newline="", encoding="utf-8-sig"
        ) as review_file:
            reader = csv.DictReader(review_file)
            if reader.fieldnames is None or "pair" not in reader.fieldnames:
                raise ValueError(
                    f"Confusion-pair dataset is missing the 'pair' column: "
                    f"{confusion_review_path}"
                )
            for row in reader:
                value = row["pair"]
                letters = value.split("/") if value else []
                if (
                    len(letters) != 2
                    or any(
                        len(letter) != 1
                        or letter not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                        for letter in letters
                    )
                    or letters[0] == letters[1]
                ):
                    raise ValueError(
                        f"Invalid confusion pair {value!r} in "
                        f"{confusion_review_path}"
                    )
                pairs.add(tuple(sorted(letters)))
    return tuple(sorted(pairs))


def build_pair_features(letters, templates, thresholds, pairs):
    """Select pairwise features whose template gap is at least 1.5 thresholds."""
    letters = np.asarray(letters, dtype=str)
    templates = np.asarray(templates, dtype=np.float64)
    thresholds = np.asarray(thresholds, dtype=np.float64)
    expected_shape = (len(letters), len(FEATURE_NAMES))
    if templates.shape != expected_shape or thresholds.shape != expected_shape:
        raise ValueError(
            f"templates and thresholds must have shape {expected_shape}"
        )
    if not np.isfinite(templates).all() or not np.isfinite(thresholds).all():
        raise ValueError("templates and thresholds must contain only finite values")
    if np.any(thresholds <= 0):
        raise ValueError("thresholds must be greater than zero")
    letter_index = {str(letter): index for index, letter in enumerate(letters)}
    if len(letter_index) != len(letters):
        raise ValueError("letters must be unique")

    pair_features = {}
    for pair in pairs:
        first_letter, second_letter = pair
        if first_letter not in letter_index or second_letter not in letter_index:
            raise ValueError(f"Confusion pair {pair!r} is missing a letter template")
        first_index = letter_index[first_letter]
        second_index = letter_index[second_letter]
        pair_thresholds = np.maximum(
            thresholds[first_index], thresholds[second_index]
        )
        gap_ratios = (
            np.abs(templates[first_index] - templates[second_index])
            / pair_thresholds
        )
        pair_features[pair] = tuple(
            FEATURE_NAMES[index]
            for index in np.flatnonzero(
                gap_ratios >= PAIR_FEATURE_MIN_GAP_OVER_THRESHOLD
            )
        )
    return pair_features


def _write_pair_features(output_path, pair_features):
    """Write the precomputed tuple-keyed feature table as a Python module."""
    pair_features_path = output_path.with_name(
        f"{output_path.stem}_pair_features.py"
    )
    with pair_features_path.open("w", encoding="utf-8", newline="\n") as output_file:
        output_file.write(
            '"""Generated pair-discriminating features for ASL_Hg templates."""\n\n'
            f"PAIR_FEATURE_MIN_GAP_OVER_THRESHOLD = "
            f"{PAIR_FEATURE_MIN_GAP_OVER_THRESHOLD!r}\n"
            "PAIR_FEATURES = {\n"
        )
        for pair, features in sorted(pair_features.items()):
            if not features:
                output_file.write(f"    {pair!r}: (),\n")
                continue
            output_file.write(f"    {pair!r}: (\n")
            for feature in features:
                output_file.write(f"        {feature!r},\n")
            output_file.write("    ),\n")
        output_file.write("}\n")
    return pair_features_path


def build_template_dataset(input_path, output_path):
    """Aggregate extracted features into person summaries and letter templates."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Feature dataset not found: {input_path}")
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output paths must be different")

    with np.load(input_path, allow_pickle=False) as source:
        required = ("X", "y", "person", "letter")
        missing = [key for key in required if key not in source.files]
        if missing:
            raise ValueError(f"Feature dataset is missing required arrays: {missing}")
        features = source["X"]
        labels = source["y"].astype(str)
        people = source["person"].astype(str)
        letters = source["letter"].astype(str)
    if not np.array_equal(labels, letters):
        raise ValueError("Feature labels (y) must match the letter metadata")

    summaries = summarize_person_letter_features(features, people, letters)
    if tuple(summaries["letters"]) != tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
        raise ValueError("Expected feature samples for all ASL letters A-Z")
    template_data = build_letter_templates(
        summaries["person_medians"],
        summaries["within_person_mad"],
        summaries["letters"],
        summaries["people"],
    )
    confusion_review_path = output_path.with_name(
        f"{output_path.stem}_confusion_pairs.csv"
    )
    confusion_pairs = _load_confusion_pairs(confusion_review_path)
    pair_features = build_pair_features(
        summaries["letters"],
        template_data["templates"],
        template_data["thresholds"],
        confusion_pairs,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    parameters = {
        "expected_images_per_person_letter": EXPECTED_IMAGES_PER_PERSON_LETTER,
        "expected_people_per_letter": EXPECTED_PEOPLE_PER_LETTER,
        "noise_floor_percentile": NOISE_FLOOR_PERCENTILE,
        "handshape_k": HANDSHAPE_K,
        "orientation_k": ORIENTATION_K,
        "handshape_min_floor": HANDSHAPE_MIN_FLOOR,
        "orientation_min_floor": ORIENTATION_MIN_FLOOR,
        "auxiliary_threshold_multiplier": AUXILIARY_THRESHOLD_MULTIPLIER,
    }
    with output_path.open("wb") as output_file:
        np.savez_compressed(
            output_file,
            letters=summaries["letters"],
            people=summaries["people"],
            feature_names=np.asarray(FEATURE_NAMES),
            person_medians=summaries["person_medians"],
            within_person_mad=summaries["within_person_mad"],
            sample_counts=summaries["sample_counts"],
            templates=template_data["templates"],
            between_person_mad=template_data["between_person_mad"],
            noise_floor_p90=template_data["noise_floor"],
            thresholds=template_data["thresholds"],
            feature_roles=template_data["feature_roles"],
            k_values=template_data["k_values"],
            minimum_floors=template_data["minimum_floors"],
            parameters_json=np.asarray(json.dumps(parameters, sort_keys=True)),
        )

    review_paths = _write_template_reviews(output_path, summaries, template_data)
    pair_features_path = _write_pair_features(output_path, pair_features)
    print(f"Templates: {output_path}")
    print(f"Person-letter templates: {template_data['templates'].shape}")
    print(
        f"Accepted images per person-letter: {summaries['sample_counts'].min()}-"
        f"{summaries['sample_counts'].max()} (expected 100)"
    )
    print(f"Template review: {review_paths[0]}")
    print(f"Confusion-pair review: {review_paths[1]}")
    print(f"Pair features: {pair_features_path}")
    return template_data["templates"]


def main(argv=None):
    default_input = REPOSITORY_ROOT / "dataset" / "ASL_Hg_landmarks.npz"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=default_input)
    feature_output = REPOSITORY_ROOT / "dataset" / "ASL_Hg_features.npz"
    parser.add_argument(
        "--output",
        type=Path,
        default=feature_output,
        help="Output file containing one feature vector per extracted image",
    )
    parser.add_argument(
        "--templates-output",
        type=Path,
        default=REPOSITORY_ROOT / "dataset" / "ASL_Hg_templates.npz",
        help="Output file containing per-person summaries and letter templates",
    )
    args = parser.parse_args(argv)
    extract_feature_dataset(args.input, args.output)
    build_template_dataset(args.output, args.templates_output)


if __name__ == "__main__":
    main()
