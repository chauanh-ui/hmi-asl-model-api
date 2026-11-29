# Bàn giao phần Feedback AI (Chi → Châu Anh), 29/11/2026

Repo AI: `tree115/hmi-asl-model-api`, nhánh **`chi/feedback-primary`** (bản `feedback-l1-v5`).
Đây là nhánh backup của Chi, **chưa merge vào `main`**. Chi tiết API: [HANDOFF_FEEDBACK.md](HANDOFF_FEEDBACK.md).

## 1. Chạy

```powershell
git clone https://github.com/tree115/hmi-asl-model-api.git
cd hmi-asl-model-api
git checkout chi/feedback-primary
./setup.ps1          # lần đầu
./start-ai.ps1       # cổng 8001
```

FE (`chauanh-ui/hmi-asl-app`, nhánh `thuong`) và BE (`HoaiiThuongg/hci_backend`, `master`) chạy như cũ.
FE đã gọi `POST /api/v1/ai/feedback` ở màn Luyện tập nên chỉ cần trỏ `AI_URL` về server này.

Test: `python -m unittest api.testing.test_feedback_api feedback.testing.test_feedback_level1 feedback.testing.test_history_summary errors.testing.test_detection errors.testing.test_orientation3d features.testing.test_descriptors features.testing.test_feature_extraction` (97 test) và `python -m scripts.check_handoff` (8/8).

## 2. AI đã làm xong (nhánh này)

| Phần | Kết quả |
| --- | --- |
| Chỉ tính **một** thành phần sai chính (H/O/L/M); thành phần lệch khác vào `suppressed_components` | Không còn báo sai cả 3 thành phần cùng lúc |
| Mẫu chuẩn từ 12 người (ASL-HG + 2 bộ khác) | Làm đúng bị báo lệch: 99% → 61% (leave-one-signer-out) |
| Gợi ý gom theo ngón: "Hãy duỗi thẳng ngón trỏ, ngón giữa, ngón áp út và ngón út." | Kiểm tra trên 15 cặp chữ hay nhầm |
| "Tay bạn đang giống chữ S hơn chữ A." (`similar_sign`, đặt trước `hint`) | Lấy từ classifier |
| Hướng chấm bằng **góc 3D** (dùng z), ngưỡng ≥ 20° | Chỉ đúng lỗi hướng 71% → 99,9% |
| J/Z: hình tay đúng mà vẽ sai → lỗi chuyển động, gợi ý theo số đo ("móc ngón út sang ngang") | Trước đây bị bỏ qua |
| `highlight_landmarks`: điểm cần tô trên tay người học | **FE chưa vẽ** |
| `descriptors`: ngón `[cái, trỏ, giữa, áp út, út]`, hướng, vị trí, chuyển động (có lọc nhiễu) | **FE chưa hiển thị** |
| Lật tay trái về chiều tay phải | Quy ước: FE gửi `Right` cho tay phải thật (`AI_TEMPLATE_HANDEDNESS=Right`) |

## 3. Việc còn lại (ưu tiên từ trên xuống)

### FE (Châu Anh)
1. **Bỏ chấm giả từ V2** ở `src/pages/S3Practice.tsx` (~dòng 349–359): khi AI trả `not_evaluated` +
   `unsupported_target`, FE đang gọi `mockClassify` (đúng ngẫu nhiên 45%) và **lưu vào BE**, làm hỏng
   số liệu "hay sai nhất". Thay bằng nhận diện từ thật (`predictWord` + Holistic như `S7Game.tsx`) hoặc
   hiện "chưa chấm được từ này".
2. **Tô ngón sai**: vẽ các điểm trong `feedbacks[0].highlight_landmarks` (và các đoạn nối giữa hai điểm
   liền nhau cùng ngón, ví dụ 5–6–7–8) bằng màu cảnh báo trên overlay khung xương ở `src/lib/vision.ts`.
   Chỉ số là landmark gốc; lật x khi vẽ như overlay đang làm.
3. (Tùy chọn) Hiện `descriptors.learner.handshape.label` cạnh `descriptors.reference.handshape.label`
   ("Bạn: nắm tay · Mẫu: duỗi cả bốn ngón"), đánh dấu `reference.finger_mismatch`.
4. Lỗi nhỏ: J/Z bị ghi là "từ"; gợi ý "dễ nhầm 4/1/9" (model không nhận chữ số); chữ "WLASL"; chữ Q
   dùng nhầm video P (BE `app/seed.py` `MEDIA_BY_LABEL`); từ V2 chưa có video.

### Kiểm tra trên người thật (cần làm trước buổi user test)
5. **Chữ B bằng tay phải, lòng bàn tay hướng camera** → không được báo "xoay cổ tay… hướng vào người".
   Nếu bị: đặt biến môi trường `AI_TEMPLATE_HANDEDNESS=Left` rồi chạy lại AI. Thử thêm vài lần bằng
   **tay trái**.
6. Cố ý làm sai theo bảng, ghi lại (chữ luyện, tay làm, câu nhận được):

   | Luyện | Làm | Câu đúng phải nói |
   | --- | --- | --- |
   | B | tay A | duỗi 4 ngón |
   | S | tay A | đưa ngón cái lại gần ngón giữa, áp út, út |
   | U | tay V | khép ngón trỏ với ngón giữa |
   | H | tay U | xoay bàn tay để các ngón chỉ sang ngang |
   | J | giữ yên hình I | tay gần như đứng yên, hãy vẽ |
   | A, B, L, Y | làm đúng | không bị báo sai |

### Nhóm cần chốt
7. Ngưỡng tăng cấp feedback (module: sai 3 lần; báo cáo: 2 lần; FE mock: 1→2→3).
8. Merge `chi/feedback-primary` vào `main` (PR) khi đã thử xong mục 5–6.

## 4. Về nhánh `Tuyen` (đã review 29/11) — **không merge**

- Server không khởi động: `models/onnx_alphabet/preprocessing.py` bị định dạng lại → lệch checksum;
  `features/feature_extraction.py` import `mediapipe`, `scipy` (không có trong requirements).
- Tách từ commit cũ `dcb8261`: thiếu `/feedback`, model từ GestureSign, README mới của `main`.
- Mẫu chuẩn bị lật ngược tay phải (trích bằng MediaPipe bản cũ gắn nhãn "Left" cho tay phải): chữ A
  làm đúng bằng tay phải bị điểm hướng 46,7 (2 đặc trưng vượt ngưỡng) thay vì 86,6.
- `/predict/landmarks` bắt buộc `handedness` (thiếu → 422). Bỏ vị trí (44 đặc trưng) làm hỏng test.
- Commit kèm 26.000 ảnh dataset, ảnh debug, file 7,8 MB.
- Ý tưởng đáng giữ: ngưỡng theo MAD từng người, danh sách đặc trưng phân biệt từng cặp chữ (A/S...).

## 5. Việc khác của Chi chưa xong

- Trang thu dữ liệu tay thật: https://tree115.github.io/signora-collector/ (repo `tree115/signora-collector`),
  dữ liệu tự gửi về Google Drive của Chi (thư mục "Signora Collector data"). Script đọc dữ liệu
  `scripts/collector_data.py` nằm ở nhánh `chi/collector` (máy Chi, **chưa commit**).
- Chưa có chế độ ghi log lượt thử trên AI để đo feedback với người thật (đề xuất: bật bằng biến môi
  trường, ghi landmark + kết quả ra file JSONL, rồi viết script tính tỷ lệ chỉ đúng thành phần).
