import cv2
import numpy as np

# =====================================================================
# 1) IMAGE-LEVEL AUGMENTATION
#    Dùng để: (a) huấn luyện nhánh CNN trên ảnh, (b) sinh thêm ảnh test/train
# =====================================================================


def aug_brightness(img, rng, lo=0.5, hi=1.6):
    """Brightness: nhân độ sáng (lo<1 tối hơn, hi>1 sáng hơn)."""
    return cv2.convertScaleAbs(img, alpha=rng.uniform(lo, hi), beta=0)


def aug_contrast(img, rng, lo=0.6, hi=1.6):
    """Contrast: kéo giãn/nén quanh giá trị sáng trung bình."""
    f = rng.uniform(lo, hi)
    m = img.mean()
    return np.clip((img.astype(np.float32) - m) * f + m, 0, 255).astype(np.uint8)


def aug_rotate(img, rng, max_deg=25):
    """Rotation: mô phỏng bàn tay nghiêng."""
    h, w = img.shape[:2]
    a = rng.uniform(-max_deg, max_deg)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)


def aug_scale_translate(img, rng, scale=(0.8, 1.25), shift=0.1):
    """Scaling/Translation: tay xa/gần, lệch khỏi tâm khung."""
    h, w = img.shape[:2]
    s = rng.uniform(*scale)
    tx, ty = rng.uniform(-shift, shift, 2) * (w, h)
    M = np.array(
        [[s, 0, (1 - s) * w / 2 + tx], [0, s, (1 - s) * h / 2 + ty]], np.float32
    )
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)


def aug_blur_noise(img, rng):
    """Blur/Noise: mô phỏng camera chất lượng thấp."""
    out = img
    if rng.random() < 0.5:
        k = int(rng.choice([3, 5, 7]))
        out = cv2.GaussianBlur(out, (k, k), 0)
    if rng.random() < 0.5:
        noise = rng.normal(0, rng.uniform(3, 15), out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out


def aug_occlusion(img, rng, max_frac=0.25):
    """Occlusion: che ngẫu nhiên một mảng nhỏ của ảnh."""
    h, w = img.shape[:2]
    out = img.copy()
    bw = max(int(w * rng.uniform(0.1, max_frac)), 1)
    bh = max(int(h * rng.uniform(0.1, max_frac)), 1)
    x = int(rng.integers(0, max(w - bw, 1)))
    y = int(rng.integers(0, max(h - bh, 1)))
    out[y : y + bh, x : x + bw] = rng.integers(0, 256, 3)
    return out


IMAGE_OPS = [
    aug_brightness,
    aug_contrast,
    aug_rotate,
    aug_scale_translate,
    aug_blur_noise,
    aug_occlusion,
]


def random_augment(img, rng=None, p=0.5, ops=IMAGE_OPS):
    """Áp dụng ngẫu nhiên từng phép với xác suất p."""
    rng = rng or np.random.default_rng()
    out = img
    for op in ops:
        if rng.random() < p:
            out = op(out, rng)
    return out


# =====================================================================
# 2) LANDMARK-LEVEL AUGMENTATION
#    Dùng để huấn luyện bộ phân loại chữ cái trên 21 điểm landmark.
#    Nhanh hơn nhiều so với augment ảnh rồi chạy lại MediaPipe.
# =====================================================================


def normalize_landmarks(lm):
    """Dời cổ tay về gốc, chia cho khoảng cách xa nhất -> bất biến vị trí/kích thước."""
    lm = np.asarray(lm, np.float32).copy()
    lm -= lm[0]
    scale = np.linalg.norm(lm[:, :2], axis=1).max()
    return lm / max(float(scale), 1e-6)


def augment_landmarks(
    lm,
    rng=None,
    max_deg=20,
    scale=(0.85, 1.15),
    shift=0.05,
    noise=0.01,
    max_drop=3,
):
    """lm: (21,3) toạ độ chuẩn hoá 0..1 (đầu ra của landmarker).
    Trả về (21,3) đã augment VÀ đã normalize.
    """
    rng = rng or np.random.default_rng()
    pts = np.asarray(lm, np.float32).copy()

    # Rotation + Scaling + Translation (trên mặt phẳng ảnh)
    a = np.deg2rad(rng.uniform(-max_deg, max_deg))
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    center = pts[:, :2].mean(0)
    xy = (pts[:, :2] - center) @ R.T * rng.uniform(*scale) + center
    xy += rng.uniform(-shift, shift, 2)

    # Noise: mô phỏng sai số landmark do ảnh mờ/nhiễu
    pts[:, :2] = xy + rng.normal(0, noise, xy.shape)
    pts[:, 2] += rng.normal(0, noise, len(pts))

    pts = normalize_landmarks(pts)

    # Occlusion: một vài khớp "mất" -> đưa về gốc (vị trí cổ tay sau normalize)
    k = int(rng.integers(0, max_drop + 1))
    if k:
        idx = rng.choice(np.arange(1, 21), k, replace=False)
        pts[idx] = 0.0
    return pts


def augment_landmark_dataset(X, y, n_copies=5, seed=0, **kw):
    """X: (N,21,3) landmark thô; y: (N,). Trả về X_aug, y_aug gồm bản gốc đã normalize + n_copies bản augment."""
    rng = np.random.default_rng(seed)
    Xo, yo = [], []
    for lm, lab in zip(X, y):
        Xo.append(normalize_landmarks(lm))
        yo.append(lab)
        for _ in range(n_copies):
            Xo.append(augment_landmarks(lm, rng, **kw))
            yo.append(lab)
    return np.stack(Xo), np.array(yo)


# =====================================================================
# 3) RETRY KHI KHÔNG DETECT ĐƯỢC TAY
#    Chỉ dùng phép quang học (không đổi hình học) nên toạ độ landmark
#    vẫn khớp với ảnh gốc, không cần quy đổi ngược.
# =====================================================================


def extract_with_retry(landmarker, img_bgr, n_tries=6, seed=0):
    out = landmarker(img_bgr)
    if out is not None:
        return out
    rng = np.random.default_rng(seed)
    for _ in range(n_tries):
        v = aug_contrast(aug_brightness(img_bgr, rng, 0.7, 1.8), rng, 0.7, 1.8)
        if rng.random() < 0.3:
            v = cv2.GaussianBlur(v, (3, 3), 0)
        out = landmarker(v)
        if out is not None:
            return out
    return None
