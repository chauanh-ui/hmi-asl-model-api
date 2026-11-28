import cv2, numpy as np, mediapipe as mp
from pathlib import Path

FINGERS = {
    "cái": (1, 2, 3, 4),
    "trỏ": (5, 6, 7, 8),
    "giữa": (9, 10, 11, 12),
    "áp út": (13, 14, 15, 16),
    "út": (17, 18, 19, 20),
}


def _point_to_chain_dist(p, chain_pts):
    """Khoảng cách 2D nhỏ nhất từ điểm p tới các đoạn xương của một ngón."""
    best = np.inf
    for a, b in zip(chain_pts[:-1], chain_pts[1:]):
        ab = b - a
        t = np.clip(np.dot(p - a, ab) / max(float(np.dot(ab, ab)), 1e-9), 0.0, 1.0)
        best = min(best, float(np.linalg.norm(p - (a + t * ab))))
    return best


def finger_occlusion(lm, thickness_ratio=0.30, z_margin_ratio=0.05):
    """Phát hiện ngón A bị ngón B che (heuristic từ landmark, không phải kết quả của model).

    Một khớp xa (DIP/IP hoặc đầu ngón) của A bị coi là bị che bởi B khi:
      - vị trí 2D của nó nằm trong bề dày một ngón (thickness) quanh xương của B, và
      - z của nó lớn hơn z của B một khoảng margin (z càng nhỏ càng gần camera).
    Ngưỡng tính theo kích thước tay (cổ tay -> gốc ngón giữa) nên không phụ thuộc cỡ ảnh.

    Trả về list (ngón_bị_che, ngón_che, tỉ_lệ_khớp_bị_che, [chỉ_số_landmark]).
    """
    lm = np.asarray(lm, np.float32)
    xy, z = lm[:, :2], lm[:, 2]
    hand = float(np.linalg.norm(xy[0] - xy[9]))
    thick = thickness_ratio * hand
    margin = z_margin_ratio * hand

    result = []
    for a_name, a_chain in FINGERS.items():
        distal = a_chain[-2:]  # chỉ xét 2 khớp xa; khớp gốc luôn nằm sát ngón bên cạnh
        for b_name, b_chain in FINGERS.items():
            if a_name == b_name:
                continue
            b_pts = xy[list(b_chain)]
            b_z = float(np.mean(z[list(b_chain)]))
            hidden = [
                j
                for j in distal
                if _point_to_chain_dist(xy[j], b_pts) < thick and z[j] - b_z > margin
            ]
            frac = len(hidden) / len(distal)
            if frac >= 0.5:
                result.append((a_name, b_name, frac, hidden))
    result.sort(key=lambda r: -r[2])
    return result


def occluded_indices(lm, **kw):
    s = set()
    for _, _, _, idx in finger_occlusion(lm, **kw):
        s.update(idx)
    return sorted(s)


def mark_occluded(img, lm, w, h):
    """Khoanh vàng các khớp nghi bị che để nhìn ra ngay trên ảnh debug."""
    r = max(6, w // 60)
    for j in occluded_indices(lm):
        p = (int(lm[j][0] * w), int(lm[j][1] * h))
        cv2.circle(img, p, r, (0, 255, 255), 2, cv2.LINE_AA)
    return img


def describe(lm, **kw):
    occ = finger_occlusion(lm, **kw)
    if not occ:
        return "không phát hiện ngón bị che"
    return "; ".join(f"ngón {a} bị ngón {b} che" for a, b, _, _ in occ)


_hands = mp.solutions.hands.Hands(
    static_image_mode=True, max_num_hands=1, min_detection_confidence=0.4
)  # hạ nhẹ để không bỏ sót ảnh hơi tối/mờ


def enhance(img):
    """Chỉ dùng để cứu ảnh tối: tăng sáng + CLAHE. Toạ độ landmark không đổi."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l = cv2.createCLAHE(2.0, (8, 8)).apply(lab[..., 0])
    l = np.clip(255 * (l / 255.0) ** 0.6, 0, 255).astype(np.uint8)  # gamma < 1
    return cv2.cvtColor(cv2.merge([l, lab[..., 1], lab[..., 2]]), cv2.COLOR_LAB2BGR)


def detect(img):
    res = _hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if not res.multi_hand_landmarks:
        return None
    lm = np.array(
        [[p.x, p.y, p.z] for p in res.multi_hand_landmarks[0].landmark], np.float32
    )
    wl = np.array(
        [[p.x, p.y, p.z] for p in res.multi_hand_world_landmarks[0].landmark],
        np.float32,
    )
    side = res.multi_handedness[0].classification[0].label
    return lm, wl, side


def sanity(lm, wl, w, h):
    """Trả về lý do loại, hoặc None nếu landmark hợp lý."""
    xy = lm[:, :2]
    # 1) quá nhiều điểm nằm ngoài khung -> model đang đoán
    if ((xy < -0.02) | (xy > 1.02)).any(axis=1).sum() >= 3:
        return "landmark_ngoai_khung"
    # 2) bàn tay quá nhỏ -> landmark không đáng tin
    if np.linalg.norm((xy[0] - xy[9]) * [w, h]) < 0.08 * min(w, h):
        return "tay_qua_nho"
    # 3) độ dài xương 3D (world landmarks, đơn vị mét) phải hợp lý so với lòng bàn tay
    palm = np.linalg.norm(wl[0] - wl[9])
    if palm < 1e-6:
        return "world_landmark_loi"
    for chain in FINGERS.values():
        seg = np.linalg.norm(np.diff(wl[[0, *chain]], axis=0), axis=1)[1:] / palm
        if (seg < 0.10).any() or (
            seg > 0.90
        ).any():  # ngưỡng rộng, chỉnh lại theo dữ liệu
            return "xuong_ngon_bat_thuong"
    return None


def check_image(path):
    img = cv2.imread(str(path))
    if img is None:
        return dict(keep=False, reason="doc_anh_loi")
    h, w = img.shape[:2]

    out = detect(img) or detect(enhance(img))  # thử lại với ảnh đã tăng sáng
    if out is None:
        return dict(keep=False, reason="khong_thay_tay")  # tối/mờ quá -> loại
    lm, wl, side = out

    bad = sanity(lm, wl, w, h)
    if bad:
        return dict(keep=False, reason=bad)

    # Che khuất chỉ GHI NHẬN, không loại (nhiều chữ cái tay tự che nhau một cách hợp lệ)
    occ = finger_occlusion(lm)  # hàm của bạn
    return dict(keep=True, reason="ok", lm=lm, side=side, occluded=bool(occ))


def normalize(lm, side):
    p = lm.copy()
    if side == "Left":  # lật về cùng một tay nếu dataset có cả hai tay
        p[:, 0] = 1 - p[:, 0]
    p -= p[0]
    v = p[9, :2]
    ang = np.arctan2(v[0], -v[1])  # xoay để cổ tay -> gốc ngón giữa hướng lên
    c, s = np.cos(ang), np.sin(ang)
    p[:, :2] = p[:, :2] @ np.array([[c, -s], [s, c]]).T
    p /= np.linalg.norm(p[9, :2]) + 1e-9  # chuẩn hoá theo cỡ tay
    return p.ravel()


def drop_class_outliers(feats, z_thresh=5.0):
    """feats: (N, 63). Trả về mask giữ lại, dùng median/MAD nên bền với outlier."""
    med = np.median(feats, axis=0)
    d = np.linalg.norm(feats - med, axis=1)
    mad = np.median(np.abs(d - np.median(d))) + 1e-9
    z = 0.6745 * (d - np.median(d)) / mad
    return z < z_thresh


# ---- chạy toàn bộ ----
root = Path("alphabet")
for cls_dir in sorted(p for p in root.iterdir() if p.is_dir()):
    rows = []
    for f in cls_dir.glob("*.[jp][pn]g"):
        r = check_image(f)
        if r["keep"]:
            r["path"] = f
            r["feat"] = normalize(r["lm"], r["side"])
            rows.append(r)
        else:
            print(f"LOẠI {f.name}: {r['reason']}")

    keep = drop_class_outliers(np.stack([r["feat"] for r in rows]))
    for r, k in zip(rows, keep):
        if not k:
            print(f"LOẠI {r['path'].name}: outlier_trong_lop")
    final = [r for r, k in zip(rows, keep) if k]
    print(f"{cls_dir.name}: giữ {len(final)}")
