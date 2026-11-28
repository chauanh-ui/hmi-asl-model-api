from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm
from errors.handshape import HANDSHAPE_FEATURES
from errors.orientation import ORIENTATION_FEATURES
from features import feature_extraction
from features.extract_landmark_test.handmarker import (
    DirectHandLandmarker,
    enhance,
    get_full_model_path,
)

GROUPS = {
    "handshape": np.arange(0, 40),  # 25 góc, 15 khoảng cách
    "orientation": np.arange(40, 44),  # 4 đặc trưng hướng bàn tay
    # "location": np.arange(44, 46),  # tọa độ cổ tay x, y
}
FEATURE_COUNT = 44
IDX = np.arange(FEATURE_COUNT)

# Trọng số khi gộp điểm tổng; movement chưa được tính.
WEIGHTS = {"handshape": 0.5, "orientation": 0.2}  # "location": 0.15

# Sàn std ở đơn vị đặc trưng: góc đã chia 180, khoảng cách đã chuẩn hóa,
# và tọa độ được lấy trực tiếp từ landmarks.
STD_MIN = np.full(FEATURE_COUNT, 0.05)
STD_MIN[:25] = 0.02
# STD_MIN[44:46] = 0.02  # tọa độ cổ tay

FEATURES = {
    **HANDSHAPE_FEATURES,
    **{index + 40: feature for index, feature in ORIENTATION_FEATURES.items()},
}


@lru_cache(maxsize=1)
def _get_hand_landmarker():
    return DirectHandLandmarker(get_full_model_path())


def _extract_from_image(img, include_debug=False):
    landmarker = _get_hand_landmarker()
    detection = landmarker(img)
    if detection is None:
        return None, None

    landmarks, _, frame_width, frame_height = detection
    landmarks_xy = np.asarray(landmarks, dtype=float)[:, :2]
    norm_landmarks = feature_extraction.preprocess_hand(
        landmarks_xy, frame_width, frame_height
    )
    features = feature_extraction.extract_static_phonological_features(norm_landmarks)
    debug_crop = (
        enhance(landmarker.crop_from_landmarks(img, landmarks_xy))
        if include_debug
        else None
    )
    return features, debug_crop


def extract_from_image(path):
    img = cv2.imread(str(path))
    if img is None:
        return None
    features, _ = _extract_from_image(img)
    return features


def extract_from_image_with_debug(path):
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    return _extract_from_image(img, include_debug=True)


# def build_dataset(root, per_class=500, skip=("nothing",)):
#     X, y = [], []
#     for cls_dir in sorted(Path(root).iterdir()):
#         if not cls_dir.is_dir() or cls_dir.name in skip:
#             continue
#         files = sorted(cls_dir.glob("*.jpg"))[:per_class]
#         for f in tqdm(files, desc=cls_dir.name):
#             # feat = extract_from_image(f)
#             try:
#                 feat = extract_from_image(f)
#             except ValueError as e:
#                 print(f"[SKIP] {f}: {e}")
#                 continue
#             if feat is not None:
#                 X.append(feat)
#                 y.append(cls_dir.name)
#     return np.array(X), np.array(y)


def build_dataset(root, per_class=500, skip=("nothing",)):
    X, y = [], []
    statistics = {}

    for cls_dir in sorted(Path(root).iterdir()):
        if not cls_dir.is_dir() or cls_dir.name in skip:
            continue

        files = sorted(cls_dir.glob("*.jpg"))[:per_class]

        success = 0
        skipped = 0
        no_hand = 0

        for f in tqdm(files, desc=cls_dir.name):
            try:
                feat = extract_from_image(f)

                if feat is None:
                    no_hand += 1
                    continue

                X.append(feat)
                y.append(cls_dir.name)
                success += 1

            except ValueError as e:
                skipped += 1
                print(f"[SKIP] {f.name}: {e}")

        statistics[cls_dir.name] = {
            "total": len(files),
            "success": success,
            "invalid_landmarks": skipped,
            "no_hand_detected": no_hand,
        }

    print("\n===== DATASET STATISTICS =====")
    for label, stats in statistics.items():
        print(
            f"{label}: {stats['success']}/{stats['total']} "
            f"valid | {stats['invalid_landmarks']} invalid | "
            f"{stats['no_hand_detected']} no hand"
        )

    return np.array(X), np.array(y)


def build_templates(X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if X.ndim != 2 or X.shape[1] != FEATURE_COUNT:
        raise ValueError(f"X phải có dạng (số_mẫu, {FEATURE_COUNT})")
    if y.ndim != 1 or len(y) != len(X):
        raise ValueError("y phải là vector nhãn có cùng số phần tử với X")

    templates = {}
    for c in np.unique(y):
        Xc = X[y == c][:, IDX]
        Xc = Xc[np.isfinite(Xc).all(axis=1)]
        if not len(Xc):
            raise ValueError(f"Không có mẫu hợp lệ cho nhãn {c!r}")

        floor = STD_MIN[IDX]
        mean, std = Xc.mean(0), np.maximum(Xc.std(0), floor)
        z = np.abs(Xc - mean) / std
        Xc = Xc[(z > 3).mean(1) < 0.1]  # lọc nhiễu
        if not len(Xc):
            raise ValueError(f"Tất cả mẫu của nhãn {c!r} bị loại khi lọc nhiễu")
        templates[c] = (Xc.mean(0), np.maximum(Xc.std(0), floor))
    return templates


def save_templates(path, templates):
    """Persist prebuilt templates for reuse by the API."""
    if not templates:
        raise ValueError("templates không được để trống")

    labels = np.asarray(list(templates), dtype=str)
    means = np.stack([templates[label][0] for label in labels]).astype(float)
    stds = np.stack([templates[label][1] for label in labels]).astype(float)
    if means.shape[1:] != (FEATURE_COUNT,) or stds.shape != means.shape:
        raise ValueError(
            f"Mỗi template phải chứa mean/std có {FEATURE_COUNT} đặc trưng"
        )

    np.savez_compressed(path, labels=labels, means=means, stds=stds)


if __name__ == "__main__":
    X, y = build_dataset(
        "D:/thanhtuyen/HCI/dataset/asl_alphabet_train/asl_alphabet_train",
        per_class=500,
    )
    np.save("X.npy", X)
    np.save("y.npy", y)

    templates = build_templates(X, y)
    save_templates("dataset/asl_alphabet_train", templates)
