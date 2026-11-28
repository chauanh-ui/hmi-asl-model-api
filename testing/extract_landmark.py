"""Extract and normalize static ASL hand landmarks from dataset/ASL_Hg.

The saved confidence is MediaPipe's handedness-classification score. MediaPipe
Hands does not expose a separate per-image detection score.
"""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}
IMAGE_NAME_PATTERN = re.compile(r"^(?P<person>[^_]+)_(?P<letter>[A-Z])_(?P<image>.+)$")
STAT_KEYS = ("total", "detected", "accepted")


def parse_image_metadata(image_path, letter):
    """Read person, letter, and image ID from names such as P10_A_1000.jpg."""
    match = IMAGE_NAME_PATTERN.match(image_path.stem)
    if match is None or match.group("letter") != letter:
        raise ValueError("filename_must_match_person_letter_image_id")
    return match.group("person"), match.group("letter"), match.group("image")


def normalize_landmarks(landmarks, handedness, canonical_handedness="Right"):
    """Move the wrist to zero, scale by wrist-to-middle-MCP distance, and mirror."""
    points = np.asarray(landmarks, dtype=np.float32)
    if points.shape != (21, 3) or not np.isfinite(points).all():
        raise ValueError("landmarks_must_be_finite_21_by_3")
    if handedness not in ("Left", "Right"):
        raise ValueError("handedness_must_be_Left_or_Right")
    if canonical_handedness not in ("Left", "Right"):
        raise ValueError("canonical_handedness_must_be_Left_or_Right")

    points = points.copy()
    points -= points[0]
    scale = float(np.linalg.norm(points[9, :2]))
    if not np.isfinite(scale) or scale <= 1e-6:
        raise ValueError("invalid_wrist_to_middle_mcp_distance")
    points /= scale

    if handedness != canonical_handedness:
        points[:, 0] *= -1
    return points


def _new_counts():
    return {key: 0 for key in STAT_KEYS}


def _update_counts(counts, field):
    if field == "total":
        counts["total"] += 1
    elif field == "detected":
        counts["detected"] += 1
    elif field == "accepted":
        counts["accepted"] += 1


def _counts_with_rates(counts):
    total = counts["total"]
    return {
        **counts,
        "detection_rate": counts["detected"] / total if total else 0.0,
        "accepted_rate": counts["accepted"] / total if total else 0.0,
    }


def _read_image(image_path):
    data = np.fromfile(str(image_path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _write_outputs(output_path, accepted, rejected, statistics):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as output_file:
        np.savez_compressed(
            output_file,
            landmarks_raw=np.asarray(accepted["raw"], dtype=np.float32).reshape(-1, 21, 3),
            landmarks_normalized=np.asarray(accepted["normalized"], dtype=np.float32).reshape(-1, 21, 3),
            confidence=np.asarray(accepted["confidence"], dtype=np.float32),
            handedness=np.asarray(accepted["handedness"], dtype=np.str_),
            person=np.asarray(accepted["person"], dtype=np.str_),
            letter=np.asarray(accepted["letter"], dtype=np.str_),
            image=np.asarray(accepted["image"], dtype=np.str_),
            image_path=np.asarray(accepted["image_path"], dtype=np.str_),
            canonical_handedness=np.asarray(statistics["canonical_handedness"]),
        )

    rejected_path = output_path.with_suffix(".rejected.csv")
    with rejected_path.open("w", newline="", encoding="utf-8-sig") as rejected_file:
        writer = csv.DictWriter(
            rejected_file,
            fieldnames=("image", "person", "letter", "reason", "confidence"),
        )
        writer.writeheader()
        writer.writerows(rejected)

    statistics_path = output_path.with_suffix(".stats.json")
    statistics_path.write_text(
        json.dumps(statistics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return rejected_path, statistics_path


def extract_dataset(
    dataset_root,
    output_path,
    min_confidence=0.5,
    min_detection_confidence=0.5,
    canonical_handedness="Right",
):
    """Extract valid samples, reject failures, and write NPZ plus reports."""
    dataset_root = Path(dataset_root)
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_root}")
    if not 0.0 <= min_confidence <= 1.0:
        raise ValueError("min_confidence must be between 0 and 1")
    if not 0.0 <= min_detection_confidence <= 1.0:
        raise ValueError("min_detection_confidence must be between 0 and 1")
    if canonical_handedness not in ("Left", "Right"):
        raise ValueError("canonical_handedness must be Left or Right")

    accepted = defaultdict(list)
    rejected = []
    overall = _new_counts()
    by_person = defaultdict(_new_counts)
    by_letter = defaultdict(_new_counts)
    hands = mp.solutions.hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=min_detection_confidence,
    )

    try:
        for letter_dir in sorted(path for path in dataset_root.iterdir() if path.is_dir()):
            letter = letter_dir.name
            image_paths = sorted(
                path
                for path in letter_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
            for image_path in image_paths:
                relative_image = image_path.relative_to(dataset_root).as_posix()
                try:
                    person, image_letter, image_id = parse_image_metadata(
                        image_path, letter
                    )
                except ValueError as error:
                    person, image_letter, image_id = "UNKNOWN", letter, image_path.stem
                    reason = str(error)
                    _update_counts(overall, "total")
                    _update_counts(by_person[person], "total")
                    _update_counts(by_letter[letter], "total")
                    rejected.append(
                        {
                            "image": relative_image,
                            "person": person,
                            "letter": image_letter,
                            "reason": reason,
                            "confidence": "",
                        }
                    )
                    continue

                _update_counts(overall, "total")
                _update_counts(by_person[person], "total")
                _update_counts(by_letter[letter], "total")

                image = _read_image(image_path)
                if image is None:
                    reason, confidence = "image_read_failed", ""
                else:
                    result = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                    if not result.multi_hand_landmarks:
                        reason, confidence = "no_hand_detected", ""
                    else:
                        _update_counts(overall, "detected")
                        _update_counts(by_person[person], "detected")
                        _update_counts(by_letter[letter], "detected")
                        if not result.multi_handedness or not result.multi_handedness[0].classification:
                            reason, confidence = "handedness_unavailable", ""
                        else:
                            classification = result.multi_handedness[0].classification[0]
                            confidence = float(classification.score)
                            handedness = classification.label
                            raw = np.asarray(
                                [
                                    [point.x, point.y, point.z]
                                    for point in result.multi_hand_landmarks[0].landmark
                                ],
                                dtype=np.float32,
                            )
                            if not np.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                                reason = "invalid_handedness_confidence"
                            elif confidence < min_confidence:
                                reason = "low_handedness_confidence"
                            else:
                                try:
                                    normalized = normalize_landmarks(
                                        raw, handedness, canonical_handedness
                                    )
                                except ValueError as error:
                                    reason = str(error)
                                else:
                                    _update_counts(overall, "accepted")
                                    _update_counts(by_person[person], "accepted")
                                    _update_counts(by_letter[letter], "accepted")
                                    accepted["raw"].append(raw)
                                    accepted["normalized"].append(normalized)
                                    accepted["confidence"].append(confidence)
                                    accepted["handedness"].append(handedness)
                                    accepted["person"].append(person)
                                    accepted["letter"].append(image_letter)
                                    accepted["image"].append(image_id)
                                    accepted["image_path"].append(relative_image)
                                    continue

                rejected.append(
                    {
                        "image": relative_image,
                        "person": person,
                        "letter": image_letter,
                        "reason": reason,
                        "confidence": confidence,
                    }
                )
    finally:
        hands.close()

    statistics = {
        "dataset": str(dataset_root.resolve()),
        "confidence_field": "MediaPipe handedness classification score",
        "min_confidence": min_confidence,
        "min_detection_confidence": min_detection_confidence,
        "canonical_handedness": canonical_handedness,
        "overall": _counts_with_rates(overall),
        "by_person": {
            key: _counts_with_rates(value) for key, value in sorted(by_person.items())
        },
        "by_letter": {
            key: _counts_with_rates(value) for key, value in sorted(by_letter.items())
        },
        "rejected_count": len(rejected),
        "accepted_count": len(accepted["raw"]),
    }
    rejected_path, statistics_path = _write_outputs(
        Path(output_path), accepted, rejected, statistics
    )
    print(
        f"Accepted {statistics['accepted_count']}/{overall['total']} samples "
        f"({statistics['overall']['accepted_rate']:.1%})."
    )
    print(f"Landmarks: {output_path}")
    print(f"Rejected images: {rejected_path}")
    print(f"Statistics: {statistics_path}")
    for label, counts in statistics["by_person"].items():
        print(
            f"Person {label}: detected {counts['detected']}/{counts['total']} "
            f"({counts['detection_rate']:.1%}), accepted "
            f"{counts['accepted']}/{counts['total']} ({counts['accepted_rate']:.1%})"
        )
    for label, counts in statistics["by_letter"].items():
        print(
            f"Letter {label}: detected {counts['detected']}/{counts['total']} "
            f"({counts['detection_rate']:.1%}), accepted "
            f"{counts['accepted']}/{counts['total']} ({counts['accepted_rate']:.1%})"
        )
    return statistics


def main(argv=None):
    repository_root = Path(__file__).resolve().parents[1]
    default_dataset = repository_root / "dataset" / "ASL_Hg"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=default_dataset)
    parser.add_argument(
        "--output",
        type=Path,
        default=default_dataset.parent / "ASL_Hg_landmarks.npz",
    )
    parser.add_argument("--min-confidence", type=float, default=0.5)
    parser.add_argument("--min-detection-confidence", type=float, default=0.5)
    parser.add_argument(
        "--canonical-handedness", choices=("Left", "Right"), default="Right"
    )
    args = parser.parse_args(argv)
    extract_dataset(
        args.dataset,
        args.output,
        min_confidence=args.min_confidence,
        min_detection_confidence=args.min_detection_confidence,
        canonical_handedness=args.canonical_handedness,
    )


if __name__ == "__main__":
    main()