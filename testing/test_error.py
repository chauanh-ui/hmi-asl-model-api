import json
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from errors.error_detection_static import (
    FEATURE_COUNT,
    load_templates,
    main as detect_feature_errors,
)
from features.feature_sample import (
    extract_from_image_with_debug as extract_image_with_debug,
)

# # =========================
# # CONFIGURATION
# # =========================

SAMPLE_DATASET = Path(
    r"D:\thanhtuyen\HCI\dataset\asl_alphabet_train\asl_alphabet_train"
)
SAMPLE_LIMIT_PER_CLASS = 5
TEST_DATASET = Path(r"D:\thanhtuyen\HCI\dataset\asl_alphabet_test\asl_alphabet_test")

TEMPLATE_PATH = (
    Path(__file__).resolve().parents[1] / "dataset" / "asl_alphabet_train.npz"
)
RESULTS_PATH = (
    Path(__file__).resolve().parents[1] / "error_detection_pipeline_results.npz"
)

SKIP_CLASSES = ("nothing",)


# # =========================
# # LOAD TEMPLATES
# # =========================


def load_reference_templates():
    path = TEMPLATE_PATH

    if not path.is_file():
        raise FileNotFoundError(f"Template file not found: {path.resolve()}")

    templates = load_templates(str(path.resolve()))

    print(f"Loaded {len(templates)} templates")

    return templates


DEBUG_DIR = Path(__file__).resolve().parents[1] / "debug_landmarks"
DEBUG_DIR.mkdir(parents=True, exist_ok=True)


def extract_from_image(path):
    features, debug_image = extract_image_with_debug(path)
    if features is None:
        return None

    features = np.asarray(features, dtype=float)

    if features.shape != (FEATURE_COUNT,):
        raise ValueError(f"Expected {FEATURE_COUNT} features, got {features.shape}")

    if not np.isfinite(features).all():
        raise ValueError("Extracted features must contain only finite values")

    output_path = DEBUG_DIR / f"{Path(path).stem}_hand_crop.jpg"
    if not cv2.imwrite(str(output_path), debug_image):
        raise OSError(f"Cannot save hand crop: {output_path}")
    print(f"Saved hand crop: {output_path}")

    return features


# # =========================
# # ERROR DETECTION
# # =========================


def error_detection(features, target, templates):
    features = np.asarray(features, dtype=float)
    if features.shape != (FEATURE_COUNT,):
        raise ValueError(f"Expected {FEATURE_COUNT} features, got {features.shape}")

    if not np.isfinite(features).all():
        return {"score": None, "components": {}, "errors": ["invalid_features"]}

    try:
        return detect_feature_errors(features, target, templates)

    except KeyError as exc:
        raise ValueError(f"No template for target {target!r}") from exc


# # =========================
# # TEST DATASET
# # =========================


def run_test_dataset(root, templates, limit_per_class=None):
    results = []
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Test dataset directory not found: {root.resolve()}")
    if limit_per_class is not None and limit_per_class <= 0:
        raise ValueError("limit_per_class must be positive")

    stats = {
        "total": 0,
        "success": 0,
        "no_hand": 0,
        "invalid": 0,
        "missing_template": 0,
    }

    samples = []
    for entry in sorted(root.iterdir()):
        if entry.is_dir():
            files = sorted(
                path
                for path in entry.iterdir()
                if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
            )
            if limit_per_class is not None:
                files = files[:limit_per_class]
            samples.append((entry.name, files))
        elif entry.is_file() and entry.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            target = entry.stem
            if target.endswith("_test"):
                target = target[: -len("_test")]
            samples.append((target, [entry]))

    if not any(files for _, files in samples):
        raise ValueError(f"No supported image files found under {root.resolve()}")

    for target, files in samples:
        if target in SKIP_CLASSES:
            continue

        if target not in templates:
            print(f"[WARNING] No template for {target}")
            stats["missing_template"] += len(files)
            continue

        for file in tqdm(files, desc=target):
            stats["total"] += 1

            try:
                features = extract_from_image(file)
                if features is None:
                    stats["no_hand"] += 1
                    continue

                detection = error_detection(features, target, templates)
                results.append(
                    {
                        "image": str(file.relative_to(root)),
                        "dataset": root.name,
                        "target": target,
                        "features": features,
                        "detection": detection,
                    }
                )

                stats["success"] += 1

            except ValueError as exc:
                stats["invalid"] += 1
                print(f"[SKIP] {file.name}: {exc}")

    return results, stats


# # =========================
# # DISPLAY RESULTS
# # =========================


def print_results(dataset_name, results, stats):
    print(f"\n========== {dataset_name} STATISTICS ==========")

    for key, value in stats.items():
        print(f"{key}: {value}")

    by_target = {}
    for item in results:
        by_target.setdefault(item["target"], []).append(item["detection"]["score"])
    if by_target:
        print("\nAverage detection score by target:")
        for target, scores in sorted(by_target.items()):
            valid_scores = [score for score in scores if score is not None]
            average = np.mean(valid_scores) if valid_scores else float("nan")
            print(f"  {target}: {average:.1f} ({len(valid_scores)}/{len(scores)})")

    print("\n========== SAMPLE RESULTS ==========")
    for item in results[:10]:
        print(
            f"{item['image']} [{item['target']}]: "
            f"score={item['detection'].get('score')}, "
            f"errors={item['detection'].get('errors', [])}"
        )


def save_results(path, results):
    path = Path(path)
    features = (
        np.stack([item["features"] for item in results])
        if results
        else np.empty((0, FEATURE_COUNT), dtype=float)
    )
    np.savez_compressed(
        path,
        datasets=np.asarray([item["dataset"] for item in results], dtype=str),
        images=np.asarray([item["image"] for item in results], dtype=str),
        targets=np.asarray([item["target"] for item in results], dtype=str),
        features=features,
        scores=np.asarray(
            [
                (
                    item["detection"].get("score")
                    if item["detection"].get("score") is not None
                    else np.nan
                )
                for item in results
            ],
            dtype=float,
        ),
        detections=np.asarray(
            [json.dumps(item["detection"], ensure_ascii=False) for item in results],
            dtype=str,
        ),
    )


# # =========================
# # MAIN
# # =========================

if __name__ == "__main__":
    templates = load_reference_templates()

    sample_results, sample_stats = run_test_dataset(
        SAMPLE_DATASET, templates, limit_per_class=SAMPLE_LIMIT_PER_CLASS
    )
    test_results, test_stats = run_test_dataset(TEST_DATASET, templates)

    print_results("TRAINING SAMPLE", sample_results, sample_stats)
    print_results("TEST DATASET", test_results, test_stats)
    save_results(RESULTS_PATH, sample_results + test_results)

    print(f"\nFeature extraction and error detection completed: {RESULTS_PATH}")
