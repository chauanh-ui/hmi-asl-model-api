from pathlib import Path

import cv2
import mediapipe
import numpy as np

from ai_edge_litert.interpreter import Interpreter  # pip install ai-edge-litert


def get_full_model_path():
    model_path = (
        Path(mediapipe.__file__).parent
        / "modules"
        / "hand_landmark"
        / "hand_landmark_full.tflite"
    )
    if not model_path.is_file():
        raise FileNotFoundError(
            f"MediaPipe hand landmark model not found: {model_path}"
        )
    return model_path


def enhance(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(l)
    img = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    gamma = 0.6  # <1 làm sáng vùng tối
    lut = (np.linspace(0, 1, 256) ** gamma * 255).astype(np.uint8)
    return cv2.LUT(img, lut)


class DirectHandLandmarker:
    def __init__(self, model_path, pad_ratio=0.25):
        self.it = Interpreter(model_path=str(model_path))
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.outs = self.it.get_output_details()
        self.size = int(self.inp["shape"][1])
        self.pad_ratio = pad_ratio

    def _square_pad(self, img):
        h, w = img.shape[:2]
        side = max(h, w)
        p = int(side * self.pad_ratio)
        top = p + (side - h) // 2
        bottom = p + (side - h) - (side - h) // 2
        left = p + (side - w) // 2
        right = p + (side - w) - (side - w) // 2
        return cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_REPLICATE)

    def crop_from_landmarks(self, img, landmarks, expand=2.0):
        square = self._square_pad(img)
        side_length = square.shape[0]
        points = np.asarray(landmarks, dtype=float)
        if points.shape not in ((21, 2), (21, 3)) or not np.isfinite(points).all():
            raise ValueError(
                "landmarks must be a finite array with shape (21, 2) or (21, 3)"
            )
        if not np.isfinite(expand) or expand <= 0:
            raise ValueError("expand must be positive")

        points = points[:, :2] * side_length
        wrist_to_middle = points[9] - points[0]
        angle = np.degrees(np.arctan2(wrist_to_middle[0], -wrist_to_middle[1]))
        center = (points.min(0) + points.max(0)) / 2
        crop_side = max(np.ptp(points[:, 0]), np.ptp(points[:, 1])) * expand
        crop_side = int(np.ceil(crop_side))
        if crop_side <= 0:
            raise ValueError("landmarks do not define a valid crop")

        rotation = cv2.getRotationMatrix2D(tuple(center), angle, 1.0)
        rotated = cv2.warpAffine(
            square,
            rotation,
            (square.shape[1], square.shape[0]),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        x0, y0 = np.floor(center - crop_side / 2).astype(int)
        padded = cv2.copyMakeBorder(
            rotated,
            crop_side,
            crop_side,
            crop_side,
            crop_side,
            cv2.BORDER_CONSTANT,
        )
        crop = padded[
            y0 + crop_side : y0 + 2 * crop_side,
            x0 + crop_side : x0 + 2 * crop_side,
        ]
        if crop.size == 0:
            raise ValueError("landmarks produced an empty crop")

        crop_points = points @ rotation[:, :2].T + rotation[:, 2] - [x0, y0]
        line_width = max(1, crop_side // 100)
        point_radius = max(1, crop_side // 80)
        for start, end in mediapipe.solutions.hands.HAND_CONNECTIONS:
            p1, p2 = np.rint(crop_points[[start, end]]).astype(int)
            cv2.line(
                crop,
                tuple(p1),
                tuple(p2),
                (0, 255, 0),
                line_width,
                cv2.LINE_AA,
            )
        for point in crop_points:
            cv2.circle(
                crop,
                tuple(np.rint(point).astype(int)),
                point_radius,
                (0, 0, 255),
                cv2.FILLED,
                cv2.LINE_AA,
            )
        return crop

    def _run(self, sq):
        rgb = cv2.cvtColor(cv2.resize(sq, (self.size, self.size)), cv2.COLOR_BGR2RGB)
        x = (rgb.astype(np.float32) / 255.0)[None]
        self.it.set_tensor(self.inp["index"], x)
        self.it.invoke()

        lm, ones = None, []
        for d in self.outs:
            t = self.it.get_tensor(d["index"]).reshape(-1)
            if (
                t.size == 63 and lm is None and np.abs(t).max() > 2
            ):  # toạ độ pixel, không phải world
                lm = t.reshape(21, 3)
            elif t.size == 1:
                ones.append(float(t[0]))
        presence = ones[0] if ones else 0.0  # output size-1 đầu tiên: hand presence
        return lm, presence

    def _detect_best(self, sq):
        best = None
        for flip in (False, True):  # tay trái: model quen tay phải nên thử lật
            im = cv2.flip(sq, 1) if flip else sq
            lm, score = self._run(im)
            if lm is None:
                continue
            lm = lm.copy()
            lm[:, :2] /= self.size  # về toạ độ chuẩn hoá 0..1
            lm[:, 2] /= self.size
            if flip:
                lm[:, 0] = 1.0 - lm[:, 0]
            if best is None or score > best[1]:
                best = (lm, score)
        return best

    def __call__(self, img_bgr):
        sq = self._square_pad(img_bgr)
        best = self._detect_best(sq)
        if best is None:
            best = self._detect_best(enhance(sq))

        if best is None:
            return None
        side_length = sq.shape[0]
        return best[0], best[1], side_length, side_length
