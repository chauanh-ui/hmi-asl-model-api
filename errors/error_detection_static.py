import numpy as np

from dataset.ASL_Hg_templates_pair_features import PAIR_FEATURES
from errors.handshape import HANDSHAPE_FEATURES
from errors.orientation import ORIENTATION_FEATURES

# Thứ tự ghép khớp với get_handshape_features,
# get_orientation_features và get_location_features trong feature_extraction.py.
GROUPS = {
    "handshape": np.arange(0, 40),  # 25 góc, 15 khoảng cách
    "orientation": np.arange(40, 44),  # 4 đặc trưng hướng bàn tay
    # tọa độ cổ tay x, y
}
#  "location": np.arange(44, 46),
FEATURE_COUNT = 44
IDX = np.arange(FEATURE_COUNT)
PAIR_CONFUSION_SCORE_CAP = 40.0
HANDSHAPE_SCORE_CAP_OFFSET = 15.0

# Trọng số khi gộp điểm tổng; movement chưa được tính.
WEIGHTS = {"handshape": 0.5, "orientation": 0.2}  # , "location": 0.15

# Sàn std ở đơn vị đặc trưng: góc đã chia 180, khoảng cách đã chuẩn hóa,
# và tọa độ được lấy trực tiếp từ landmarks.
STD_MIN = np.full(FEATURE_COUNT, 0.05)
STD_MIN[:25] = 0.02
# STD_MIN[44:46] = 0.02  # tọa độ cổ tay

FEATURES = {
    **HANDSHAPE_FEATURES,
    **{index + 40: feature for index, feature in ORIENTATION_FEATURES.items()},
    # 44: {"feature": "wrist_x", "unit": "normalized_coordinate", "scale": 1.0},
    # 45: {"feature": "wrist_y", "unit": "normalized_coordinate", "scale": 1.0},
}
FEATURE_INDEX_BY_NAME = {
    metadata["feature"]: index for index, metadata in FEATURES.items()
}


def load_templates(path):
    """Load templates previously persisted by save_templates()."""
    with np.load(path, allow_pickle=False) as data:
        required = {"labels", "means", "stds"}
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"Template file thiếu mảng: {', '.join(sorted(missing))}")

        labels = data["labels"]
        means = np.asarray(data["means"], dtype=float)
        stds = np.asarray(data["stds"], dtype=float)

    if labels.ndim != 1 or len(labels) == 0:
        raise ValueError("labels trong template file phải là vector không rỗng")
    if means.shape != (len(labels), FEATURE_COUNT) or stds.shape != means.shape:
        raise ValueError(
            f"means/stds trong template file phải có dạng (số_nhãn, {FEATURE_COUNT})"
        )
    if len(set(labels.tolist())) != len(labels):
        raise ValueError("labels trong template file không được trùng")
    if not np.isfinite(means).all() or not np.isfinite(stds).all() or (stds <= 0).any():
        raise ValueError("Template file chứa mean/std không hợp lệ")

    return {
        str(label): (mean.copy(), std.copy())
        for label, mean, std in zip(labels, means, stds)
    }


def load_threshold_templates(path):
    """Load per-label feature templates and tolerances from ASL_Hg_templates.npz."""
    with np.load(path, allow_pickle=False) as data:
        required = {"letters", "templates", "thresholds", "feature_names"}
        missing = required - set(data.files)
        if missing:
            raise ValueError(
                f"Threshold template file is missing arrays: {', '.join(sorted(missing))}"
            )
        labels = data["letters"].astype(str)
        templates = np.asarray(data["templates"], dtype=float)
        thresholds = np.asarray(data["thresholds"], dtype=float)
        feature_names = data["feature_names"].astype(str)

    expected_names = np.asarray(
        [FEATURES[index]["feature"] for index in range(FEATURE_COUNT)], dtype=str
    )
    if labels.ndim != 1 or len(labels) == 0 or len(set(labels.tolist())) != len(labels):
        raise ValueError("Threshold template letters must be a non-empty unique vector")
    expected_shape = (len(labels), FEATURE_COUNT)
    if templates.shape != expected_shape or thresholds.shape != expected_shape:
        raise ValueError(
            f"templates/thresholds must have shape {expected_shape}"
        )
    if feature_names.shape != (FEATURE_COUNT,) or not np.array_equal(
        feature_names, expected_names
    ):
        raise ValueError("Threshold template feature order does not match this detector")
    if (
        not np.isfinite(templates).all()
        or not np.isfinite(thresholds).all()
        or (thresholds <= 0).any()
    ):
        raise ValueError("Threshold template file contains invalid values")

    return {
        str(label): (template.copy(), threshold.copy())
        for label, template, threshold in zip(labels, templates, thresholds)
    }


def detect_pair_confusion(x, target, templates):
    """Return a likely confusable label when its selected features fit better."""
    x = np.asarray(x, dtype=float)
    if x.shape != (FEATURE_COUNT,):
        raise ValueError(f"x phải có đúng {FEATURE_COUNT} đặc trưng")
    if not np.isfinite(x).all():
        return None
    if target not in templates:
        raise KeyError(target)

    target_template, target_thresholds = templates[target]
    target_template = np.asarray(target_template, dtype=float)
    target_thresholds = np.asarray(target_thresholds, dtype=float)
    candidates = []

    for pair, feature_names in PAIR_FEATURES.items():
        if target not in pair:
            continue
        other = pair[1] if pair[0] == target else pair[0]
        if other not in templates or not feature_names:
            continue

        other_template, other_thresholds = templates[other]
        other_template = np.asarray(other_template, dtype=float)
        other_thresholds = np.asarray(other_thresholds, dtype=float)
        indices = []
        for name in feature_names:
            if name not in FEATURE_INDEX_BY_NAME:
                raise ValueError(f"Unknown pair-discriminating feature: {name}")
            indices.append(FEATURE_INDEX_BY_NAME[name])
        indices = np.asarray(indices, dtype=int)
        pair_thresholds = np.maximum(
            target_thresholds[indices], other_thresholds[indices]
        )
        target_differences = np.abs(x[indices] - target_template[indices])
        other_differences = np.abs(x[indices] - other_template[indices])
        target_distance = float(
            np.sqrt(np.mean(np.square(target_differences / pair_thresholds)))
        )
        other_distance = float(
            np.sqrt(np.mean(np.square(other_differences / pair_thresholds)))
        )
        support = float(np.mean(other_differences < target_differences))

        if other_distance > 1.0 or support <= 0.5 or other_distance >= target_distance:
            continue

        relative_improvement = (
            target_distance - other_distance
        ) / max(target_distance, 1e-12)
        if support >= 0.8 and other_distance <= 0.5 and relative_improvement >= 0.5:
            confidence = "high"
        elif (
            support >= 0.65
            and other_distance <= 0.75
            and relative_improvement >= 0.25
        ):
            confidence = "medium"
        else:
            confidence = "low"
        candidates.append(
            (
                support,
                relative_improvement,
                -other_distance,
                {
                    "looks_like": other,
                    "confidence": confidence,
                    "discriminating_features": list(feature_names),
                },
            )
        )

    if not candidates:
        return None
    return max(candidates, key=lambda item: item[:3])[3]


def _score(z):
    """z: vector z-score của 1 nhóm -> điểm 0-100."""
    rmse = np.sqrt(np.mean(np.clip(np.abs(z), 0, 4) ** 2))
    return 100 * (1 - min(rmse, 4) / 4)


def _combined_score(use, components):
    weights = np.array([WEIGHTS[group] for group in use])
    scores = np.array(
        [components[group]["score"] for group in use], dtype=float
    )
    score = float((weights * scores).sum() / weights.sum())
    if "handshape" in use:
        handshape_score = components["handshape"]["score"]
        score = min(score, handshape_score + HANDSHAPE_SCORE_CAP_OFFSET)
    return round(score, 1)


def _detect_threshold_errors(x, target, mean, thresholds, use, names):
    """Detect signed deviations when the template uses per-feature tolerances."""
    z = (x - mean) / thresholds
    result = {"components": {}}
    for group in use:
        indices = GROUPS[group]
        deviations = []
        finger_deviations = {}
        finger_scores = {}

        for index in indices:
            feature_index = int(index)
            metadata = FEATURES[feature_index]
            scale = metadata["scale"]
            signed_deviation = float(z[feature_index])
            deviation = {
                "feature": (names or {}).get(
                    feature_index, metadata["feature"]
                ),
                "reference": round(float(mean[feature_index] * scale), 4),
                "actual": round(float(x[feature_index] * scale), 4),
                "delta": round(
                    float((x[feature_index] - mean[feature_index]) * scale), 4
                ),
                "threshold": round(
                    float(thresholds[feature_index] * scale), 4
                ),
                "signed_deviation": round(signed_deviation, 4),
                "sign": int(np.sign(signed_deviation)),
                "direction": (
                    "excess"
                    if signed_deviation > 0
                    else "deficit"
                    if signed_deviation < 0
                    else "within_threshold"
                ),
                "unit": metadata["unit"],
                "outside_threshold": abs(signed_deviation) > 1.0,
            }
            if "finger" in metadata:
                finger = metadata["finger"]
                deviation["finger"] = finger
                finger_deviations.setdefault(finger, []).append(deviation)
                finger_scores.setdefault(finger, []).append(signed_deviation)
            deviations.append(deviation)

        component = {
            "score": round(float(_score(z[indices])), 1),
            "deviations": deviations,
        }
        if group == "handshape":
            component["fingers"] = {
                finger: {
                    "score": round(float(_score(finger_values)), 1),
                    "deviations": finger_deviations[finger],
                }
                for finger, finger_values in finger_scores.items()
            }
        result["components"][group] = component

    result["score"] = _combined_score(use, result["components"])
    result["target_label"] = target
    return result


def detect_errors(
    x,
    target,
    templates,
    names=None,
    use=("handshape", "orientation"),
    thresholds=None,
):
    x = np.asarray(x, dtype=float)
    if x.shape != (FEATURE_COUNT,):
        raise ValueError(f"x phải có đúng {FEATURE_COUNT} đặc trưng")

    unknown_groups = set(use) - GROUPS.keys()
    if unknown_groups:
        raise ValueError(
            f"Nhóm đặc trưng chưa được hỗ trợ: {', '.join(sorted(unknown_groups))}"
        )
    if not use:
        raise ValueError("use phải chứa ít nhất một nhóm đặc trưng")

    if not np.isfinite(x).all():
        return {
            "score": None,
            "components": {group: {"score": None, "deviations": []} for group in use},
            "errors": ["no_hand"],
        }

    if thresholds is None:
        mean, normalizer = templates[target]
    else:
        mean = templates[target]
        normalizer = thresholds
    mean = np.asarray(mean, dtype=float)
    normalizer = np.asarray(normalizer, dtype=float)
    if mean.shape != (FEATURE_COUNT,) or normalizer.shape != (FEATURE_COUNT,):
        raise ValueError(
            f"Template và ngưỡng của {target!r} phải có đúng {FEATURE_COUNT} đặc trưng"
        )
    if (
        not np.isfinite(mean).all()
        or not np.isfinite(normalizer).all()
        or (normalizer <= 0).any()
    ):
        raise ValueError(f"Template của {target!r} chứa mean/ngưỡng không hợp lệ")

    if thresholds is not None:
        return _detect_threshold_errors(
            x, target, mean, normalizer, use, names
        )

    z = (x - mean) / normalizer

    result = {"components": {}}
    for g in use:
        ks = GROUPS[g]
        zg = z[ks]
        component_deviations = []
        bad = [k for k in np.argsort(-np.abs(zg)) if abs(zg[k]) > 2]
        if bad:
            k = bad[0]
            gi = int(ks[k])
            metadata = FEATURES[gi]
            scale = metadata["scale"]
            deviation = {
                "feature": (names or {}).get(gi, metadata["feature"]),
            }
            if "finger" in metadata:
                deviation["finger"] = metadata["finger"]
            deviation.update(
                {
                    "reference": round(float(mean[gi] * scale), 4),
                    "actual": round(float(x[gi] * scale), 4),
                    "delta": round(float((x[gi] - mean[gi]) * scale), 4),
                    "unit": metadata["unit"],
                    "z_score": round(float(zg[k]), 2),
                }
            )
            component_deviations.append(deviation)

        result["components"][g] = {
            "score": round(float(_score(zg)), 1),
            "deviations": component_deviations,
        }

    result["score"] = _combined_score(use, result["components"])
    return result


def main(
    features,
    target,
    templates,
    names=None,
    use=("handshape", "orientation"),
    thresholds=None,
):
    """Detect feature deviations using templates prepared and saved separately."""
    return detect_errors(
        features,
        target,
        templates,
        names=names,
        use=use,
        thresholds=thresholds,
    )


# Ví dụ output: mỗi thành phần chỉ giữ đặc trưng có |z_score| lớn nhất.
"""
{
  "components": {
    "handshape": {
      "score": 40.0,
      "deviations": [{
        "feature": "index_pip_angle",
        "finger": "index",
        "reference": 30.0,
        "actual": 45.0,
        "delta": 15.0,
        "unit": "degree",
        "z_score": 2.4
      }]
    },
    "orientation": {"score": 88.4, "deviations": []},
    "location": {"score": 80.1, "deviations": []}
  },
  "score": 58.5
}
"""
