"""Experimental clip rules inspired by upstream motion.py; no learned motion model.

Use one median pixel hand scale for the clip to preserve translation, real time
resampling, and strict continuity. Thresholds require real signer validation.
"""

import numpy as np

VERSION = "trajectory_rules_v4"

# nhận diện một chuỗi frame nhận diện ASL J hoặc Z
"""
kết hợp: 
quỹ đạo chuyển động ngón tay 
đánh giá hình bàn tay từ bộ phân loại model 
"""


def fit_z(track):  # khớp quỹ đạo chuyển động với một hình dạng Z gồm 3 đoạn thẳng
    # Đường đi thực tế của đầu ngón trỏ, thử tìm ba đoạn chuyển động tạo thành chữ Z, sau đó đo xem đường đi thực tế lệch khỏi ba đoạn thẳng đó bao nhiêu
    """Fit the whole path to horizontal / diagonal-down / horizontal strokes.

    Displacement-based segmentation tolerates variable speed, holds and small jitter.
    Both horizontal directions are accepted for camera/handedness conventions;
    this is recognition, not certification of ASL orientation.
    """

    best = float(
        "inf"
    )  # sai lệch nhỏ nhất tìm được giữa quỹ đạo thực tế và hình dạng Z.
    for i in range(3, len(track) - 6):  # tìm vị trí phân chia 3 đoạn chuyển động
        for j in range(i + 3, len(track) - 3):
            vertices = track[
                [0, i, j, -1]
            ]  # lấy 4 điểm đại diện quỹ đạo: điểm ban đàu, kết thúc 1, kết thúc 2, điểm kết thúc
            delta = np.diff(
                vertices, axis=0
            )  # thay đổi tọa độ giữa các điểm liên tiếp
            dx, dy = delta[:, 0], delta[:, 1]
            # kiểm tra có phải z không
            # ĐK 1: Ba đoạn phải có độ dịch chuyển ngang đủ lớn và đổi hướng
            if not (
                min(abs(dx)) >= 0.10 and dx[0] * dx[1] < 0 and dx[1] * dx[2] < 0
            ):  # hướng chuyển động ngang giữa các đoạn
                continue
            # ĐK 2: đoạn giữa phải đi xuống
            if (
                dy[1] < 0.10 or vertices[-1, 1] - vertices[0, 1] < 0.10
            ):  # Điểm cuối D phải thấp hơn điểm đầu A đủ xa
                continue
            # Hai đoạn ngang không được nghiêng quá nhiều
            if abs(dy[0]) > 0.06 + 0.45 * abs(dx[0]) or abs(dy[2]) > 0.06 + 0.45 * abs(
                dx[2]
            ):
                continue
            # Hai đoạn ngang phải đủ dài
            if (
                max(abs(dx[0]), abs(dx[2])) < 0.22
            ):  # ít nhất một trong hai đoạn ngang có độ dịch chuyển từ 0.22 trở lên
                continue
            errors = []
            for (
                segment,
                start,
                end,
            ) in [  # segment: Các điểm chuyển động thực tế thuộc đoạn đang xét
                (track[: i + 1], vertices[0], vertices[1]),
                (track[i : j + 1], vertices[1], vertices[2]),
                (track[j:], vertices[2], vertices[3]),
            ]:
                vector = end - start  # Tính vector chỉ phương của đoạn thẳng lý tưởng.
                t = np.clip(
                    (segment - start) @ vector / (vector @ vector), 0, 1
                )  # Đây là phép chiếu điểm lên đoạn thẳng.
                errors.extend(
                    np.linalg.norm(
                        segment - (start + t[:, None] * vector), axis=1
                    )  # tính khoảng cách giữa chuyển động thực tế và điểm thuộc đoạn thẳng lí tưởng
                )
            # tính sai lệch tổng thể
            error = float(
                np.quantile(errors, 0.95)
            )  # Tính phân vị thứ 95 (P95) của các giá trị sai lệch.
            best = min(best, error)
    return {
        "matched": bool(best <= 0.085),
        "p95_deviation": (
            None if not np.isfinite(best) else best
        ),  # 	Sai lệch P95 nhỏ nhất tìm được.
        "max_deviation": 0.085,  # ngưỡng sai leehcj tối đa cho phép
    }


# phân tích quỹ đạo chuyển động của đầu ngón tay
def trajectory_candidates(points, timestamps):
    # chuyển về hệ tọa độ chuẩn hóa, chuyển thành mảng và đảm bảo là số thực
    pixels = np.asarray(points, dtype=float)
    # tính kích thước bàn tay, chuẩn hóa quãng đường theo kích thước bàn tay.
    scale = float(np.median(np.ptp(pixels, axis=1).max(axis=1)))
    if scale <= 1e-6:
        raise ValueError("degenerate_hand")
    # tạo thời gian các frame
    times = np.asarray(timestamps)
    grid = np.linspace(times[0], times[-1], 45)  # 45 mốc thời gian
    found, measurements = [], {}
    # Lưu ký hiệu J/Z được nhận diện là phù hợp và thông số đo lường quỹ đạo
    for label, tip in [
        ("J", 20),
        ("Z", 8),
    ]:  # landmark được theo dõi 20: đầu ngón út / 8: đầu ngón trỏ
        track = (  # quỹ đạo chuyển đạo
            np.column_stack(  # Lấy tọa độ của một landmark qua toàn bộ frame
                [
                    np.interp(grid, times, pixels[:, tip, k]) for k in range(2)
                ]  # tính toán tọa độ X,Y theo từng mốc thời gian
            )
            / scale  # chia cho kích thước bàn tay -> chuẩn hóa
        )
        track = np.column_stack(  # ghép 2 tọa độ X,Y thành mảng 2 chiều
            [
                np.convolve(  # Bổ sung 2 giá trị ở đầu và 2 giá trị ở cuối dãy
                    np.pad(track[:, k], (2, 2), mode="edge"),
                    np.ones(5) / 5,
                    mode="valid",
                )  # làm mượt quỹ đạo với Moving Average -> Giảm nhiễu trong tọa độ landmark do camera hoặc MediaPipe nhận diện không ổn định
                for k in range(2)
            ]
        )
        track -= track[
            0
        ]  # lấy tọa độ ban đầu làm gốc tọa độ mới -> đầu ngón tay đã di chuyển như thế nào so với vị trí ban đầu
        # đặc điểm nhận diện chữ J
        # đánh giá hình dạng chuyển động = tọa độ thay đổi giữa 2 biến liên tiếp + khoảng cách Euclid
        path = float(
            np.linalg.norm(np.diff(track, axis=0), axis=1).sum()
        )  # huẩn hóa theo kích thước bàn tay nên có thể hiểu là tổng quãng đường tính theo đơn vị chiều rộng/kích thước bàn tay
        low = int(track[:, 1].argmax())  # Vị trí thời điểm đạt điểm thấp nhất
        descent = float(track[:, 1].max())  # 	Ngón tay phải di chuyển xuống đủ xa.
        hook = float(
            abs(track[-1, 0] - track[low, 0])
        )  # sau khi đi xuống điểm thấp nhất, đầu ngón tay tiếp tục dịch chuyển ngang a đơn vị.
        # nếu là chữ z gọi hàm dưới k thì thôi
        z_fit = fit_z(track) if label == "Z" else None
        match = (  # đưa ra quyết định nhận diện
            (
                path >= 0.55 and descent >= 0.20 and hook >= 0.12 and low >= 8
            )  # sao có mấy cái này v ???
            if label == "J"
            else z_fit["matched"]
        )
        measurements[label] = {
            "path_hand_widths": path,
            "descent": descent,
            "hook": hook,
            "trajectory_match": bool(match),
        }
        if z_fit is not None:
            measurements[label]["three_strokes"] = z_fit
        if match:
            found.append(label)
    return found, measurements


"""
trích xuất và xử lý quỹ đạo chuyển động của đầu ngón trỏ (landmark 8), 
sau đó đưa quỹ đạo đó vào hàm fit_z() để kiểm tra xem có giống hình dạng chữ Z hay không
-> chuẩn hóa quỹ đạo theo kích thước bàn tay, tránh phụ thuộc quá nhiều vào việc người học để tay gần hay xa camera
"""


def filtered_index_path(points, timestamps):
    scale = float(
        np.median(np.linalg.norm(points[:, 9] - points[:, 0], axis=1))
    )  # tính kích thước bàn tay với landmark 9 - 0 -> euclid
    if scale < 1e-6:
        raise ValueError("Degenerate palm scale")
    grid = np.linspace(
        timestamps[0], timestamps[-1], 60
    )  # 60 giá trị phân bố đều từ thời điểm đầu tiên đến thời điểm cuối cùng
    tip = points[:, 8]
    padded = np.pad(tip, ((1, 1), (0, 0)), mode="edge")
    tip = np.stack(
        [
            np.median(padded[i : i + 3], axis=0) for i in range(len(tip))
        ]  # MediaPipe đôi khi nhận diện landmark bị lệch đột ngột ở một frame -> lọc để loại bỏ điểm nhiễu bất thường
    )  # phép lọc trung vị trên cửa sổ 3 frame
    track = (
        np.column_stack([np.interp(grid, timestamps, tip[:, k]) for k in range(2)])
        / scale
    )  # quỹ đạo không còn phụ thuộc trực tiếp vào đơn vị pixel
    track = np.column_stack(
        [
            np.convolve(
                np.pad(track[:, k], (1, 1), mode="edge"), np.ones(3) / 3, mode="valid"
            )
            for k in range(2)
        ]
    )  # Làm mượt quỹ đạo bằng Moving Average
    track -= track[0]
    return track, fit_z(track)


# chia 2 nhánh nhận diện riêng cho động và tĩnh
def recognize_motion(payload, classifier, threshold):
    frames = payload.frames
    details = {
        "version": VERSION,
        "experimental": True,
        "reason": None,
    }  # reason: Lý do khiến quá trình nhận diện không thành công hoặc chưa đủ điều kiện
    base = dict(
        status="uncertain", recognition_method=VERSION, motion_details=details
    )  # keets quar nhaanj dien mac dinh
    # status: trạng thái nhận diện
    # motion_details: thông tin chi tiết về quá trình nhận diện
    if all(f.landmarks is None for f in frames):  # kiểm tra landmark
        return dict(base, status="no_hand")
    reason = None
    if len(frames) < 15:  # chỉ nhận vào hơn 15 frame ???
        reason = "insufficient_frames"
    elif any(f.landmarks is None for f in frames):  # thiếu landmark trong 1 vài frame
        reason = "tracking_lost_retry"
    elif any(f.handedness is None for f in frames):  # thiếu thông tin tay trái phải
        reason = "handedness_required"
    elif len({f.handedness for f in frames}) != 1:  # thay đổi tay giữa các frame
        reason = "hand_changed_retry"
    elif (
        max(np.diff([f.timestamp_ms for f in frames])) > 250
    ):  # khoảng cách giữa 2 frame liên tiếp = 250ms
        reason = "capture_gap_retry"
    if reason:
        details["reason"] = reason
        return base
    try:
        features = [  # tạo đặc trưng cho từng frame
            classifier.features(f.landmarks, payload.image_width, payload.image_height)
            for f in frames
        ]  # chưa hiểu hàm này lắm
        points = np.asarray([f.landmarks for f in frames])[:, :, :2] * [
            payload.image_width,
            payload.image_height,
        ]  # chuyển thành array
        (
            candidates,
            measurements,
        ) = trajectory_candidates(  # 1: chữ cái nhận diện J/Z và các đặc điểm đo lường  # phân tích quỹ đạo chuyển động
            points, [f.timestamp_ms for f in frames]
        )
        track, fitted = filtered_index_path(  # xem là z không
            points, [f.timestamp_ms for f in frames]
        )
        candidates = [letter for letter in candidates if letter != "Z"]

        if fitted["matched"]:
            candidates.append("Z")
        measurements["Z"].update(
            trajectory_match=fitted["matched"], three_strokes=fitted
        )
        details.update(
            index_path_normalized=track.tolist(),
            landmark_index=8,
            handshape_assessed=True,  # Đánh dấu rằng bước đánh giá handshape đã được thực hiện
            handshape_assessment_scope="classifier_gate_not_skill_diagnosis",
        )
    except ValueError:
        return dict(base, status="invalid_landmarks")
    """
    kiểm tra: 
    Handshape: Hình dạng bàn tay phải phù hợp với nhóm chữ cái tương ứng.
    Movement: Quỹ đạo chuyển động phải phù hợp với J hoặc Z ở bước trước.
    """
    probabilities = classifier.predict_proba(
        np.asarray(features)
    )  # nhận toàn bộ các vector features để dự đoán xác suất thuộc từng lớp handshape
    labels = np.asarray(classifier.labels)[
        probabilities.argmax(axis=1)
    ]  # Chọn nhãn có xác suất cao nhất ở mỗi frame
    mean_scores = probabilities.mean(axis=0)
    details["onnx_frame_summary"] = {
        "frames": len(frames),  # tổng số frame
        "label_counts": {
            str(label): int(np.sum(labels == label)) for label in np.unique(labels)
        },  # số lần mỗi nhãn được dự đoán
        "top3_mean_frame_scores": [
            {"label": str(classifier.labels[i]), "score": float(mean_scores[i])}
            for i in np.argsort(mean_scores)[::-1][:3]
        ],  # 3 lớp có điểm cao nhất
        "semantics": "Static handshape scores only; not motion confidence",
    }
    # xác suất cao nhất hơn 50% mới được
    confident = (
        probabilities.max(axis=1) >= threshold
    )  # kiểm tra độ tin cậy từng frame
    # Shape family and motion must agree; the requested target never picks a label.
    agreements = {  # cho phép handshape của chữ J được phân loại vào nhóm I/J, còn Z được phân loại vào nhóm D/Z.
        letter: float(np.mean(confident & np.isin(labels, family)))
        for letter, family in [
            ("J", ["I", "J"]),
            ("Z", ["D", "Z"]),
        ]  # chạy classifier rồi phân loại là J: I vs J/ Z: D vs Z
    }
    # Both checks are mandatory; geometry and the requested label cannot bypass ONNX.
    shape_pass = {"J": agreements["J"] >= 0.5, "Z": agreements["Z"] >= 0.5}
    details["shape_gate_passed"] = shape_pass
    details["shape_family_threshold"] = 0.5
    details["classifier_frame_threshold"] = threshold
    details["z_shape_source"] = "classifier" if shape_pass["Z"] else "unconfirmed"
    accepted = [letter for letter in candidates if shape_pass[letter]]
    details.update(measurements=measurements, shape_family_agreement=agreements)
    if len(accepted) != 1:
        details["reason"] = "motion_or_handshape_not_confirmed"
        if payload.target_label.strip().upper() == "Z":
            details["reason"] = (
                "z_handshape_not_confirmed"
                if fitted["matched"] and not shape_pass["Z"]
                else (
                    "index_path_not_confirmed"
                    if shape_pass["Z"] and not fitted["matched"]
                    else "motion_or_handshape_not_confirmed"
                )
            )
        return dict(base, usable=len(frames))
    label = accepted[0]
    details["reason"] = "trajectory_and_handshape_matched"
    # No fabricated probability: classifier confidence is not confidence in a rule.
    return dict(
        base,
        status="recognized",
        usable=len(frames),
        predicted_label=label,
        valid=True,
        matches_target=label == payload.target_label.strip().upper(),
    )
