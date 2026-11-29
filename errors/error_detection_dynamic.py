"""Dynamic, time-aligned feature templates for sign error detection."""

from collections.abc import Mapping

import numpy as np

from errors.handshape import HANDSHAPE_FEATURES
from errors.location import LOCATION_FEATURES, N_LOCATION_FEATURES
from errors.movement import MOVEMENT_FEATURES, N_MOVEMENT_FEATURES
from errors.orientation import (
    N_ORIENTATION_FEATURES,
    ORIENTATION_FEATURES,
)

HANDSHAPE_COUNT = len(HANDSHAPE_FEATURES)
LOCATION_START = HANDSHAPE_COUNT + N_ORIENTATION_FEATURES
MOVEMENT_START = LOCATION_START + N_LOCATION_FEATURES
FEATURE_COUNT = MOVEMENT_START + 3
SCHEMA_VERSION = 1

GROUPS = {
    "handshape": np.arange(0, HANDSHAPE_COUNT),
    "orientation": np.arange(HANDSHAPE_COUNT, HANDSHAPE_COUNT + N_ORIENTATION_FEATURES),
    "location": np.arange(LOCATION_START, MOVEMENT_START),
    "movement": np.arange(MOVEMENT_START, FEATURE_COUNT),
}
GROUPS_WITH_DURATION = (*GROUPS, "duration")
WEIGHTS = {
    "handshape": 0.35,
    "orientation": 0.15,
    "location": 0.2,
    "movement": 0.2,
    "duration": 0.1,
}

STD_MIN = np.full(FEATURE_COUNT, 0.05, dtype=float)
STD_MIN[:25] = 0.02
STD_MIN[LOCATION_START:MOVEMENT_START] = 0.02
STD_MIN[MOVEMENT_START:] = 0.01
DURATION_STD_MIN = 0.05
MOVEMENT_GLOBAL_STD_MIN = np.array([0.01, 0.02, 0.02, 0.02], dtype=float)

FEATURES = {
    **HANDSHAPE_FEATURES,
    **{
        index + HANDSHAPE_COUNT: metadata
        for index, metadata in ORIENTATION_FEATURES.items()
    },
    **{
        index + LOCATION_START: metadata
        for index, metadata in LOCATION_FEATURES.items()
    },
    MOVEMENT_START: {
        "feature": "wrist_speed",
        "unit": "shoulder_widths_per_frame",
        "scale": 1.0,
    },
    MOVEMENT_START
    + 1: {
        "feature": "wrist_delta_x",
        "unit": "shoulder_widths",
        "scale": 1.0,
    },
    MOVEMENT_START
    + 2: {
        "feature": "wrist_delta_y",
        "unit": "shoulder_widths",
        "scale": 1.0,
    },
}


# kiểm tra tính hợp lệ của dữ liệu template trước khi đưa vào hệ thống nhận diện chữ ký hiệu động

"""
Có đúng kích thước (shape).
Không bị thiếu dữ liệu hoặc chứa giá trị lỗi.
Không có độ lệch chuẩn âm.
Có giá trị hợp lý để sử dụng trong quá trình so sánh đặc trưng chuyển động.
"""


def _validate_template_arrays(
    labels, means, stds, duration_means, duration_stds, movement_means, movement_stds
):
    labels = np.asarray(labels)
    means = np.asarray(means, dtype=float)
    stds = np.asarray(stds, dtype=float)
    duration_means = np.asarray(duration_means, dtype=float)
    duration_stds = np.asarray(duration_stds, dtype=float)
    movement_means = np.asarray(movement_means, dtype=float)
    movement_stds = np.asarray(movement_stds, dtype=float)

    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("labels trong template phải là vector không rỗng")
    label_names = [str(label) for label in labels.tolist()]
    if any(not label for label in label_names) or len(set(label_names)) != len(labels):
        raise ValueError("labels trong template phải không rỗng và không trùng")
    if (
        means.ndim != 3
        or means.shape[0] != len(labels)
        or means.shape[2] != FEATURE_COUNT
    ):
        raise ValueError(f"means phải có dạng (số_nhãn, T, {FEATURE_COUNT})")
    if means.shape[1] < 1 or stds.shape != means.shape:
        raise ValueError("stds phải cùng shape với means và T phải dương")
    n_labels = len(labels)
    if duration_means.shape != (n_labels,) or duration_stds.shape != (n_labels,):
        raise ValueError("duration_means/stds phải có shape (số_nhãn,)")
    if (
        movement_means.shape != (n_labels, N_MOVEMENT_FEATURES)
        or movement_stds.shape != movement_means.shape
    ):
        raise ValueError(
            f"movement_means/stds phải có shape (số_nhãn, {N_MOVEMENT_FEATURES})"
        )
    arrays = (
        means,
        stds,
        duration_means,
        duration_stds,
        movement_means,
        movement_stds,
    )
    if any(not np.isfinite(array).all() for array in arrays):
        raise ValueError("Template chứa NaN hoặc infinity")
    if (stds < 0).any() or (duration_stds < 0).any() or (movement_stds < 0).any():
        raise ValueError("Các độ lệch chuẩn trong template không được âm")
    if (duration_means < 0).any():
        raise ValueError("duration_means không được âm")

    return {
        "labels": np.asarray(label_names),
        "means": means,
        "stds": np.maximum(stds, STD_MIN[None, None, :]),
        "duration_means": duration_means,
        "duration_stds": np.maximum(duration_stds, DURATION_STD_MIN),
        "movement_means": movement_means,
        "movement_stds": np.maximum(movement_stds, MOVEMENT_GLOBAL_STD_MIN[None, :]),
    }


# tải lên template động (tạm chưa có)
def load_templates(path):
    """Load dynamic templates with per-step and whole-sequence statistics."""
    with np.load(path, allow_pickle=False) as data:
        required = {
            "schema_version",
            "labels",
            "means",
            "stds",
            "duration_means",
            "duration_stds",
            "movement_means",
            "movement_stds",
        }
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"Template thiếu mảng: {', '.join(sorted(missing))}")
        if int(np.asarray(data["schema_version"]).item()) != SCHEMA_VERSION:
            raise ValueError("Phiên bản schema template không được hỗ trợ")
        templates = _validate_template_arrays(
            data["labels"],
            data["means"],
            data["stds"],
            data["duration_means"],
            data["duration_stds"],
            data["movement_means"],
            data["movement_stds"],
        )
        target_frames = np.asarray(
            data["target_frames"]
            if "target_frames" in data
            else templates["means"].shape[1]
        )
        if (
            target_frames.ndim != 0
            or int(target_frames.item()) != templates["means"].shape[1]
        ):
            raise ValueError("target_frames không khớp với chiều thời gian của means")
        templates["target_frames"] = target_frames.astype(np.int64)
        for key in ("signer_counts", "sample_counts"):
            if key in data:
                counts = np.asarray(data[key])
                if (
                    counts.shape != (len(templates["labels"]),)
                    or not np.issubdtype(counts.dtype, np.integer)
                    or (counts < 0).any()
                ):
                    raise ValueError(f"{key} phải là vector số nguyên không âm")
                templates[key] = counts.astype(np.int64)
        return templates


# căn chỉnh chuỗi chuyển động đầu vào với chuỗi chuyển động mẫu (template) bằng thuật toán DTW (Dynamic Time Warping)
# ghép frame của chuỗi chuyển động đầu vào với frame của template, tính chi phí DTW trung bình trên đường căn chỉnh
"""
Tính sai khác giữa từng frame của chuỗi đầu vào và template.
Sử dụng quy hoạch động để tìm đường đi có tổng chi phí nhỏ nhất.
Truy vết đường đi tối ưu (path), xác định frame nào tương ứng với frame nào.
Tính chi phí DTW trung bình trên đường căn chỉnh.
"""


def _dtw_path(sequence, reference, scale):
    """Return (query-index, template-index) path and normalized DTW cost."""
    n, m = len(sequence), len(reference)
    costs = np.full((n + 1, m + 1), np.inf, dtype=float)
    costs[0, 0] = 0.0
    previous = np.full((n + 1, m + 1), -1, dtype=np.int8)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            step_scale = scale[j - 1] if np.ndim(scale) == 2 else scale
            delta = (sequence[i - 1] - reference[j - 1]) / step_scale
            local = float(np.mean(np.minimum(delta * delta, 16.0)))
            options = (costs[i - 1, j - 1], costs[i - 1, j], costs[i, j - 1])
            step = int(np.argmin(options))
            costs[i, j] = local + options[step]
            previous[i, j] = step

    path = []
    i, j = n, m
    while i or j:
        if i and j:
            path.append((i - 1, j - 1))
            step = previous[i, j]
            if step == 0:
                i -= 1
                j -= 1
            elif step == 1:
                i -= 1
            else:
                j -= 1
        elif i:
            path.append((i - 1, 0))
            i -= 1
        else:
            path.append((0, j - 1))
            j -= 1
    path.reverse()
    return path, float(costs[n, m] / max(1, len(path)))


# căn chỉnh chuỗi đầu vào theo cấu trúc thời gian của template
"""
Gọi _dtw_path() để tìm đường căn chỉnh tối ưu.
Với mỗi frame trong template, tìm các frame tương ứng trong chuỗi đầu vào.
Tính giá trị trung bình của các frame đầu vào tương ứng.
Tạo chuỗi mới aligned có cùng số frame và cấu trúc với template.
"""


# dựa vào dtw ghép ở trên, đưa chuỗi đầu vào về cùng cấu trúc thời gian với template
def _align_to_template(sequence, reference, scale):
    path, distance = _dtw_path(sequence, reference, scale)
    aligned = np.empty_like(reference, dtype=float)
    for template_index in range(len(reference)):
        query_indices = [i for i, j in path if j == template_index]
        if not query_indices:
            raise ValueError("DTW tạo ra bước template chưa được căn chỉnh")
        aligned[template_index] = np.mean(sequence[query_indices], axis=0)
    return aligned, distance


# tính toán các đặc trưng chuyển động từ chuỗi đầu vào
def _sequence_movement(features):
    movement = features[:, MOVEMENT_START:FEATURE_COUNT]
    transitions = movement[1:] if len(movement) > 1 else movement
    valid = np.isfinite(transitions).all(axis=1)
    if not valid.any():
        return np.full(N_MOVEMENT_FEATURES, np.nan, dtype=float)
    values = transitions[valid]
    return np.array(
        [
            values[:, 0].mean(),
            values[:, 0].sum(),
            values[:, 1].sum(),
            values[:, 2].sum(),
        ],
        dtype=float,
    )


# trích xuất dữ liệu đầu vào từ chuỗi đặc trưng hoặc mapping mẫu trước khi ddauw vào quá trình nhận diện haowjc đánh giá lỗi
def _extract_sample_input(x, duration_seconds, movement_features):
    if isinstance(x, Mapping):  # kiểm tra dữ liệu đầu vào
        sample = x
        x = sample.get("features")
        duration_seconds = sample.get("duration_seconds", duration_seconds)
        movement_features = sample.get(
            "movement_features", sample.get("movement", movement_features)
        )
    sequence = np.asarray(x, dtype=float)
    if sequence.ndim != 2 or sequence.shape[1] != FEATURE_COUNT:
        raise ValueError(f"features phải có dạng (T, {FEATURE_COUNT})")
    if sequence.shape[0] == 0:
        return sequence, duration_seconds, movement_features
    if movement_features is None:
        movement_features = _sequence_movement(sequence)
    movement_features = np.asarray(movement_features, dtype=float)
    if movement_features.shape != (N_MOVEMENT_FEATURES,):
        raise ValueError(
            f"movement_features phải có đúng {N_MOVEMENT_FEATURES} giá trị"
        )
    if duration_seconds is not None:
        duration_seconds = float(duration_seconds)
        if not np.isfinite(duration_seconds) or duration_seconds < 0:
            raise ValueError("duration_seconds phải hữu hạn và không âm")
    return sequence, duration_seconds, movement_features


# Chuyển mức độ sai lệch của các đặc trưng thành điểm số từ 0–100.
def _score(z):
    """Convert standardized deviations to a 0-100 score."""
    if z.size == 0:
        return None
    rmse = np.sqrt(np.mean(np.minimum(np.abs(z), 4.0) ** 2))
    return 100.0 * (1.0 - min(float(rmse), 4.0) / 4.0)


# Xác định đặc trưng bị sai lệch nhiều nhất (một cái), xảy ra ở frame nào và sai lệch bao nhiêu.
def _temporal_deviation(z, actual, reference, feature_indices, names):
    flat_index = int(np.argmax(np.abs(z)))
    time_index, local_feature = np.unravel_index(flat_index, z.shape)
    feature_index = int(feature_indices[local_feature])
    metadata = FEATURES[feature_index]
    scale = metadata.get("scale", 1.0)
    deviation = {
        "feature": (names or {}).get(feature_index, metadata["feature"]),
        "time_step": int(time_index),
        "reference": round(float(reference[time_index, local_feature] * scale), 4),
        "actual": round(float(actual[time_index, local_feature] * scale), 4),
        "delta": round(
            float(
                (
                    actual[time_index, local_feature]
                    - reference[time_index, local_feature]
                )
                * scale
            ),
            4,
        ),
        "unit": metadata["unit"],
        "z_score": round(float(z[time_index, local_feature]), 2),
    }
    if "finger" in metadata:
        deviation["finger"] = metadata["finger"]
    return deviation


"""
1. Kiểm tra dữ liệu đầu vào.
2. Lấy template của chữ cần đánh giá (J hoặc Z).
3. Căn chỉnh chuỗi chuyển động bằng DTW.
4. Tính mức độ sai lệch của từng nhóm đặc trưng.
5. Xác định đặc trưng bị sai lệch nhiều nhất.
6. Tính điểm cho từng nhóm và điểm tổng thể.
7. Trả về kết quả đánh giá cùng thông tin lỗi.
"""


# hàm chính thực hiện phát hiện và đánh giá lỗi chuyển động
def detect_errors(
    x,  # chuỗi đặc trưng động tác người dùng
    target,  # kí hiệu
    templates,
    names=None,  # tên cho đặc trưng
    use=("handshape", "orientation", "location", "movement", "duration"),
    duration_seconds=None,  # thời gian thực hiện động tác
    movement_features=None,  # đặc trưng chuyển động
):
    """Compare a [T, FEATURE_COUNT] sample against a DTW-aligned label template.

    ``x`` may be the feature matrix or a sample mapping containing ``features``,
    ``duration_seconds``, and ``movement_features``.
    """
    unknown_groups = set(use) - set(GROUPS_WITH_DURATION)  # kiểm tra nhóm
    if unknown_groups:
        raise ValueError(
            f"Nhóm đặc trưng chưa được hỗ trợ: {', '.join(sorted(unknown_groups))}"
        )
    if not use:
        raise ValueError("use phải chứa ít nhất một nhóm đặc trưng")
    if target not in templates["labels"].tolist():
        raise KeyError(target)

    # kiểm tra dữ liệu đầu vào
    sequence, duration_seconds, movement_features = _extract_sample_input(
        x, duration_seconds, movement_features
    )
    if sequence.shape[0] == 0 or not np.isfinite(sequence).all():
        return {
            "score": None,
            "components": {group: {"score": None, "deviations": []} for group in use},
            "errors": ["no_hand"],
        }
    if "duration" in use and duration_seconds is None:
        raise ValueError("duration_seconds cần có khi chấm nhóm duration")
    if not np.isfinite(movement_features).all():
        return {
            "score": None,
            "components": {group: {"score": None, "deviations": []} for group in use},
            "errors": ["no_hand"],
        }

    # lấy template tương ứng và chữ cần đánh giá
    label_index = templates["labels"].tolist().index(target)
    reference = templates["means"][label_index]
    std = templates["stds"][label_index]
    # căn chỉnh chuỗi đầu vào bằng DTW
    aligned, dtw_distance = _align_to_template(
        sequence,
        reference,
        np.maximum(std, STD_MIN[None, :]),
    )
    z = (aligned - reference) / std  # Tính Z-score cho từng đặc trưng tại từng frame.
    result = {"components": {}, "dtw_distance": round(dtw_distance, 4)}

    # đánh giá từng nhóm đặc trưng và tính điểm tổng thể
    for group in use:
        if group == "duration":
            mean = float(templates["duration_means"][label_index])
            std_duration = max(
                float(templates["duration_stds"][label_index]), DURATION_STD_MIN
            )
            z_duration = (duration_seconds - mean) / std_duration
            deviation = []
            if abs(z_duration) > 2:
                deviation.append(
                    {
                        "feature": "duration",
                        "reference": round(mean, 4),
                        "actual": round(duration_seconds, 4),
                        "delta": round(duration_seconds - mean, 4),
                        "unit": "seconds",
                        "z_score": round(float(z_duration), 2),
                    }
                )
            result["components"][group] = {
                "score": round(float(_score(np.asarray([z_duration]))), 1),
                "deviations": deviation,
            }
            continue

        indices = GROUPS[group]
        group_z = z[:, indices]
        group_score = _score(group_z)
        deviations = []
        if group == "movement":
            movement_mean = templates["movement_means"][label_index]
            movement_std = np.maximum(
                templates["movement_stds"][label_index], MOVEMENT_GLOBAL_STD_MIN
            )
            movement_z = (movement_features - movement_mean) / movement_std
            group_score = _score(np.concatenate([group_z.ravel(), movement_z]))
            if group_z.size and np.max(np.abs(group_z)) >= np.max(np.abs(movement_z)):
                if np.max(np.abs(group_z)) > 2:
                    deviations.append(
                        _temporal_deviation(
                            group_z,
                            aligned[:, indices],
                            reference[:, indices],
                            indices,
                            names,
                        )
                    )
            elif np.max(np.abs(movement_z)) > 2:
                movement_index = int(np.argmax(np.abs(movement_z)))
                metadata = MOVEMENT_FEATURES[movement_index]
                scale = metadata.get("scale", 1.0)
                deviations.append(
                    {
                        "feature": metadata["feature"],
                        "reference": round(
                            float(movement_mean[movement_index] * scale), 4
                        ),
                        "actual": round(
                            float(movement_features[movement_index] * scale), 4
                        ),
                        "delta": round(
                            float(
                                (
                                    movement_features[movement_index]
                                    - movement_mean[movement_index]
                                )
                                * scale
                            ),
                            4,
                        ),
                        "unit": metadata["unit"],
                        "z_score": round(float(movement_z[movement_index]), 2),
                    }
                )
        elif group_z.size and np.max(np.abs(group_z)) > 2:
            deviations.append(
                _temporal_deviation(
                    group_z,
                    aligned[:, indices],
                    reference[:, indices],
                    indices,
                    names,
                )
            )
        result["components"][group] = {
            "score": round(float(group_score), 1),
            "deviations": deviations,
        }

    # tính điểm chung, điểm tùy vào nhóm nòa có trọng số lớn hơn WEIGHTS
    weights = np.array([WEIGHTS[group] for group in use], dtype=float)
    scores = np.array(
        [result["components"][group]["score"] for group in use], dtype=float
    )
    result["score"] = round(float(np.average(scores, weights=weights)), 1)
    return result


# sửa cho thành lưu lại json
def main(
    features,
    target,
    templates,
    names=None,
    use=("handshape", "orientation", "location", "movement", "duration"),
    duration_seconds=None,
    movement_features=None,
):
    """Detect deviations against a time-varying template for ``target``."""
    return detect_errors(
        features,
        target,
        templates,
        names=names,
        use=use,
        duration_seconds=duration_seconds,
        movement_features=movement_features,
    )
