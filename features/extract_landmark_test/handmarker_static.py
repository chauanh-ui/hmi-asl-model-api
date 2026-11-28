import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

DEBUG_DIR = Path(__file__).resolve().parents[1] / "debug_landmarks"
DEBUG_DIR.mkdir(parents=True, exist_ok=True)

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = Path("hand_landmarker.task")

HAND_CONNECTIONS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),  # ngón cái
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),  # ngón trỏ
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),  # ngón giữa
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),  # ngón áp út
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),  # ngón út
    (0, 17),  # cạnh lòng bàn tay
]

# Mỗi ngón một màu (BGR) cho dễ phân biệt
FINGER_COLORS = {
    "thumb": (0, 165, 255),  # cam
    "index": (0, 255, 0),  # xanh lá
    "middle": (255, 255, 0),  # cyan
    "ring": (255, 0, 255),  # tím
    "pinky": (0, 0, 255),  # đỏ
    "palm": (255, 255, 255),  # trắng
}


def _conn_color(a, b):
    hi = max(a, b)
    if (a, b) == (0, 17) or (a, b) in [(0, 5), (5, 9), (9, 13), (13, 17)]:
        return FINGER_COLORS["palm"]
    if hi <= 4:
        return FINGER_COLORS["thumb"]
    if hi <= 8:
        return FINGER_COLORS["index"]
    if hi <= 12:
        return FINGER_COLORS["middle"]
    if hi <= 16:
        return FINGER_COLORS["ring"]
    return FINGER_COLORS["pinky"]


def draw_hand(img, lm, w, h):
    """Vẽ đường nối + khớp. lm: (21,3) chuẩn hoá 0..1."""
    thick = max(2, w // 200)
    pts = [(int(x * w), int(y * h)) for x, y, _ in lm]

    for a, b in HAND_CONNECTIONS:
        cv2.line(img, pts[a], pts[b], _conn_color(a, b), thick, cv2.LINE_AA)

    for i, p in enumerate(pts):
        cv2.circle(img, p, thick + 2, (255, 255, 255), -1, cv2.LINE_AA)  # viền trắng
        cv2.circle(img, p, thick, (0, 0, 255) if i == 0 else (0, 0, 0), -1, cv2.LINE_AA)
    return img


def _unrotate(lm, k, flip):
    """Đưa landmark từ ảnh đã (xoay k*90° rồi lật) về hệ toạ độ ảnh vuông gốc."""
    lm = lm.copy()
    if flip:
        lm[:, 0] = 1.0 - lm[:, 0]
    x, y = lm[:, 0].copy(), lm[:, 1].copy()
    if k == 1:
        lm[:, 0], lm[:, 1] = 1.0 - y, x
    elif k == 2:
        lm[:, 0], lm[:, 1] = 1.0 - x, 1.0 - y
    elif k == 3:
        lm[:, 0], lm[:, 1] = y, 1.0 - x
    return lm


def _coverage_weight(lm, S, side):
    """Tay trong dataset luôn to: skeleton co nhỏ thì bị trừ điểm."""
    sx = np.ptp(lm[:, 0]) * S / side
    sy = np.ptp(lm[:, 1]) * S / side
    cover = min(sx, 1.0) * min(sy, 1.0)
    return float(np.clip(cover / 0.25, 0.3, 1.0))


def ensure_model(path=DEFAULT_MODEL_PATH):
    path = Path(path)
    if not path.is_file():
        print(f"Đang tải model về {path} ...")
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


def enhance_if_dark(img_bgr, thresh=80):
    """Chỉ tăng sáng khi ảnh tối (a, c, d, e), không đụng ảnh đã ổn."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    if gray.mean() >= thresh:
        return img_bgr
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(l)
    img = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    lut = (np.linspace(0, 1, 256) ** 0.6 * 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def gamma_adjust(img, g):
    lut = (np.linspace(0, 1, 256) ** g * 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def clahe_l(img, clip=3.0):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(4, 4)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def brightness_variants(img):
    """Ảnh gốc trước, nếu ảnh tối thì thêm các bản sáng dần."""
    yield img
    m = max(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean(), 1.0)
    if m < 120:
        g = float(np.clip(np.log(120 / 255) / np.log(m / 255), 0.25, 1.0))
        yield gamma_adjust(img, g)  # kéo độ sáng TB về ~120
        yield clahe_l(gamma_adjust(img, g))
        yield clahe_l(gamma_adjust(img, 0.4))  # rất sáng
        yield cv2.convertScaleAbs(img, alpha=2.0, beta=40)


class HandLandmarkerStatic:
    """Giữ nguyên định dạng trả về của DirectHandLandmarker:
    (landmarks[21,3] chuẩn hoá 0..1 trên ảnh vuông đã pad, score, S, S)
    hoặc None nếu không phát hiện được tay.
    """

    def __init__(
        self,
        model_path=None,
        pad_ratios=(0.5, 0.3, 0.8),
        work_size=512,
        min_conf=0.2,
        rotations=(0, 1, 2, 3),
    ):
        model_path = ensure_model(model_path or DEFAULT_MODEL_PATH)
        opts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=min_conf,
            min_hand_presence_confidence=min_conf,
            min_tracking_confidence=min_conf,
        )
        self.det = vision.HandLandmarker.create_from_options(opts)
        self.pad_ratios = pad_ratios
        self.work_size = work_size
        self.rotations = rotations

    @staticmethod
    def _square_pad(img, pad_ratio):
        h, w = img.shape[:2]
        side = max(h, w)
        p = int(side * pad_ratio)
        top = p + (side - h) // 2
        bottom = p + (side - h) - (side - h) // 2
        left = p + (side - w) // 2
        right = p + (side - w) - (side - w) // 2
        # viền màu trung bình của mép ảnh, tránh vệt kéo dài của BORDER_REPLICATE
        edge = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
        color = tuple(int(c) for c in np.median(edge, axis=0))
        return cv2.copyMakeBorder(
            img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
        )

    def _detect(self, sq_bgr):
        rgb = cv2.cvtColor(sq_bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self.det.detect(mp_img)
        if not res.hand_landmarks:
            return None
        lm = np.array([[p.x, p.y, p.z] for p in res.hand_landmarks[0]], np.float32)
        score = float(res.handedness[0][0].score)
        return lm, score

    def __call__(self, img_bgr):
        if isinstance(img_bgr, (str, Path)):
            img_bgr = cv2.imdecode(
                np.fromfile(str(img_bgr), dtype=np.uint8), cv2.IMREAD_COLOR
            )
            if img_bgr is None:
                raise FileNotFoundError("Không đọc được ảnh")

        side = max(img_bgr.shape[:2])
        best = None  # (lm, score, S, S, quality)

        for var in brightness_variants(img_bgr):
            for pad in self.pad_ratios:
                sq = self._square_pad(var, pad)
                S = sq.shape[0]
                base = cv2.resize(
                    sq, (self.work_size, self.work_size), interpolation=cv2.INTER_CUBIC
                )
                for k in self.rotations:
                    rot = np.ascontiguousarray(np.rot90(base, k))
                    for flip in (False, True):
                        im = np.ascontiguousarray(cv2.flip(rot, 1)) if flip else rot
                        out = self._detect(im)
                        if out is None:
                            continue
                        lm, score = out
                        lm = _unrotate(lm, k, flip)
                        q = score * _coverage_weight(lm, S, side)
                        if best is None or q > best[4]:
                            best = (lm, score, S, S, q)
            if best is not None and best[4] > 0.6:
                break  # đủ tốt, khỏi thử các bản sáng hơn

        return None if best is None else best[:4]


# if __name__ == "__main__":
#     test_dir = Path(r"D:\thanhtuyen\HCI\dataset\asl_alphabet_test\asl_alphabet_test")
#     DEBUG_DIR = Path(
#         "debug_hand_crop"
#     )  # bỏ dòng này nếu bạn đã định nghĩa DEBUG_DIR ở trên

#     DEBUG_DIR.mkdir(parents=True, exist_ok=True)

#     landmarker = HandLandmarkerStatic()

#     for image_path in sorted(test_dir.glob("*")):
#         if image_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
#             continue

#         print(f"\nProcessing: {image_path.name}")

#         # Đọc ảnh (imdecode để an toàn với đường dẫn có ký tự Unicode trên Windows)
#         img = cv2.imdecode(
#             np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR
#         )
#         if img is None:
#             print(f"[FAILED] {image_path.name}: Không đọc được ảnh")
#             continue

#         out = landmarker(img)

#         if out is None:
#             print(f"[FAILED] {image_path.name}: Không tìm thấy tay")
#             continue

#         lm, score, w, h = out
#         print("score:", score)

#         # Tạo ảnh debug với đúng mức pad mà lần detect thành công đã dùng
#         side = max(img.shape[:2])
#         pad = max((w / side - 1) / 2, 0.0)
#         debug_image = HandLandmarkerStatic._square_pad(img, pad)
#         debug_image = cv2.resize(debug_image, (w, h))  # đảm bảo khớp kích thước S

#         # Vẽ landmarks
#         # for x, y, _ in lm:
#         #     cv2.circle(debug_image, (int(x * w), int(y * h)), 3, (0, 0, 255), -1)
#         draw_hand(debug_image, lm, w, h)
#         # Lưu ảnh
#         output_path = DEBUG_DIR / f"{image_path.stem}_hand_crop.jpg"

#         if not cv2.imwrite(str(output_path), debug_image):
#             raise OSError(f"Cannot save hand crop: {output_path}")

#         print(f"[OK] Saved: {output_path}")

#     print("\nFinished processing all images!")


try:
    from .hand_augment import extract_with_retry  # khi chạy bằng python -m features.xxx
except ImportError:
    from hand_augment import extract_with_retry  # khi chạy thẳng file


if __name__ == "__main__":
    test_dir = Path(r"D:\thanhtuyen\HCI\dataset\asl_alphabet_test\asl_alphabet_test")
    DEBUG_DIR = Path(
        "debug_hand_augment"
    )  # bỏ dòng này nếu đã định nghĩa DEBUG_DIR ở trên
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)

    landmarker = HandLandmarkerStatic()

    ok_list, failed_list = [], []

    for image_path in sorted(test_dir.glob("*")):
        if image_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue

        print(f"\nProcessing: {image_path.name}")

        img = cv2.imdecode(
            np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR
        )
        if img is None:
            print(f"[FAILED] {image_path.name}: Không đọc được ảnh")
            failed_list.append(image_path.name)
            continue

        out = extract_with_retry(landmarker, img)

        if out is None:
            print(f"[FAILED] {image_path.name}: Không tìm thấy tay")
            failed_list.append(image_path.name)
            continue

        lm, score, w, h = out
        print("score:", round(score, 3))

        # Ảnh debug: vẽ trên đúng mức pad mà lần detect thành công đã dùng
        side = max(img.shape[:2])
        pad = max((w / side - 1) / 2, 0.0)
        debug_image = HandLandmarkerStatic._square_pad(img, pad)
        debug_image = cv2.resize(debug_image, (w, h))
        draw_hand(debug_image, lm, w, h)

        output_path = DEBUG_DIR / f"{image_path.stem}_hand_crop.jpg"
        if not cv2.imwrite(str(output_path), debug_image):
            raise OSError(f"Cannot save hand crop: {output_path}")

        print(f"[OK] Saved: {output_path}")
        ok_list.append(image_path.name)

        # TODO: lưu X, y sau:
        #   X.append(lm); y.append(image_path.stem.split("_")[0])

    print(f"\nFinished! OK: {len(ok_list)} | FAILED: {len(failed_list)}")
    if failed_list:
        print("Ảnh thất bại:", ", ".join(failed_list))
