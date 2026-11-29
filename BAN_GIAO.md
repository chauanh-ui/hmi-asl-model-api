# Bàn giao phần HCI Feedback (Chi → Châu Anh), 29/11/2026

Từ nay **Châu Anh phụ trách toàn bộ phần feedback**: phía AI (phát hiện lỗi, sinh feedback, thích
ứng cấp), phía FE (hiển thị), đánh giá với người thật và phần viết báo cáo về feedback.
Chi không làm tiếp phần này.

Đọc theo thứ tự: file này → [HANDOFF_FEEDBACK.md](HANDOFF_FEEDBACK.md) (API, quy tắc, số liệu) →
[README.md](README.md) (cài đặt, cấu trúc thư mục).

## 0. Chi cần làm trước khi nghỉ (mỗi việc vài phút, Claude không làm thay được)

- [ ] Thêm Châu Anh làm collaborator (quyền Write) cho `tree115/hmi-asl-model-api` và
      `tree115/signora-collector` (GitHub → Settings → Collaborators).
- [ ] Chia sẻ thư mục Google Drive **"Signora Collector data"** (dữ liệu người tham gia gửi về) cho
      Châu Anh quyền Editor. Apps Script "Signora Collector" chạy bằng tài khoản Google của Chi: nếu Chi
      xóa hoặc thu hồi thì trang thu dữ liệu ngừng gửi được. Hoặc chuyển: Châu Anh làm lại theo
      `collector/apps-script/HUONG_DAN.md` (nhánh `chi/collector`) rồi thay `SUBMIT_URL` trong
      `signora-collector/index.html`.
- [ ] Báo nhóm: phần feedback chuyển cho Châu Anh; nhánh `Tuyen` không merge (mục 6).

## 1. Hệ thống hiện tại (một lượt luyện chữ cái)

```
FE (MediaPipe, landmark chưa lật gương + nhãn tay)
  → POST AI /api/v1/ai/feedback  {frames, target_label, mode, history}
      1. Classifier ONNX quyết định đúng/sai (J/Z: + luật quỹ đạo)
      2. Sai → so 46 đặc trưng với mẫu chuẩn 12 người (z-score) + hướng 3D theo góc
      3. Chỉ tính MỘT thành phần sai chính (H hình dạng / O hướng / L vị trí / M chuyển động)
      4. Sinh câu cấp 1 theo quy tắc (không LLM) + gom gợi ý theo ngón + điểm cần tô
      5. Cập nhật lịch sử, chọn cấp 1→2→3 (adaptive) hoặc luôn cấp 1 (fixed)
  ← feedbacks[], errors[], history, similar_sign, descriptors
FE lưu history theo (người học, ký hiệu, phiên), gửi errors + feedback_level sang BE /attempts
```

AI không lưu trạng thái; lịch sử do FE giữ và gửi lại mỗi lượt.

## 2. Code ở đâu

| Repo / nhánh | Nội dung |
| --- | --- |
| `tree115/hmi-asl-model-api` nhánh **`chi/feedback-primary`** | Bản mới nhất `feedback-l1-v5`, **chưa merge vào `main`** (main còn bản cũ `feedback-l1-v2`) |
| `tree115/hmi-asl-model-api` nhánh `chi/collector` | Bản sao trang thu dữ liệu + `scripts/collector_data.py` (đọc file dữ liệu, chạy qua AI) |
| `tree115/signora-collector` (GitHub Pages) | Trang thu dữ liệu: https://tree115.github.io/signora-collector/ |
| `chauanh-ui/hmi-asl-app` nhánh `thuong` | FE (đã gọi `/api/v1/ai/feedback`) |
| `HoaiiThuongg/hci_backend` `master` | BE (không cần sửa để dùng feedback) |

File chính phía AI:

| File | Vai trò |
| --- | --- |
| `api/main.py` → `feedback()` | Endpoint, ghép mọi bước |
| `feedback/feedback_generation.py` | Câu feedback, gom gợi ý theo ngón, chọn thành phần chính, gợi ý hướng/chuyển động, `similar_sign` |
| `feedback/feedback_adaptation.py`, `feedback_manager.py`, `history_summary.py` | Lịch sử lỗi, tăng/giảm cấp |
| `errors/error_detection_static.py` | So đặc trưng với mẫu (z-score) |
| `errors/orientation3d.py` | Hướng 3D, lật tay trái |
| `features/descriptors.py` | Mô tả dễ đọc 4 thành phần (ngón 0/1, hysteresis, chuyển động) |
| `scripts/multisigner_templates.py` | Tạo lại + đánh giá mẫu chuẩn (`build`, `evaluate`, `orient3d-*`, `render`) |
| `data/error_templates.npz`, `data/orientation3d_templates.npz` | Mẫu chuẩn đang dùng |
| `data/features/*.features.npz` | Landmark + đặc trưng đã trích của ASL-HG (10 người), danrasband, grassknoted: dùng để tạo lại/đánh giá mẫu mà không cần tải ảnh |

## 3. Chạy và kiểm tra

```powershell
git clone https://github.com/tree115/hmi-asl-model-api.git
cd hmi-asl-model-api
git checkout chi/feedback-primary
./setup.ps1          # lần đầu (cần uv)
./start-ai.ps1       # cổng 8001
python -m unittest api.testing.test_feedback_api feedback.testing.test_feedback_level1 feedback.testing.test_history_summary errors.testing.test_detection errors.testing.test_orientation3d features.testing.test_descriptors features.testing.test_feature_extraction
python -m scripts.check_handoff
```

Kỳ vọng: 97 test OK, check_handoff 8/8. Đánh giá lại mẫu chuẩn (không cần mediapipe):

```powershell
python -m scripts.multisigner_templates evaluate --inputs data/features/aslhg.features.npz data/features/danras.features.npz data/features/grassknoted.features.npz --baseline data/error_templates_grassknoted.npz
python -m scripts.multisigner_templates orient3d-evaluate --inputs data/features/aslhg.features.npz data/features/danras.features.npz data/features/grassknoted.features.npz
```

## 4. Quyết định đã chốt và lý do (để viết báo cáo)

| Quyết định | Lý do / bằng chứng |
| --- | --- |
| Classifier quyết định đúng/sai; so đặc trưng chỉ dùng khi đã sai | So đặc trưng còn báo lệch 61% lượt làm đúng (người lạ, LOSO) |
| Chỉ tính **một** thành phần sai/lượt, còn lại vào `suppressed_components` | Trước đây sai hình dạng kéo theo cả hướng, vị trí bị tăng cấp oan |
| Mẫu chuẩn 12 người, mỗi người trọng số như nhau | Mẫu 1 người báo lệch 99% lượt làm đúng → còn 61% |
| Hướng chấm theo góc 3D, ngưỡng max(20°, p95 của chữ) | Paper dùng 20°; chỉ đúng lỗi hướng 71% → 99,9% (LOSO) |
| Gợi ý gom theo ngón, tối đa 2 việc | Nhắc 1 đặc trưng thì sửa 1 ngón vẫn sai; ví dụ A→B: 40/40 "duỗi thẳng 4 ngón" |
| Không dùng LLM | Câu tái hiện được, so Fixed/Adaptive công bằng |
| Lật tay trái về tay phải; FE gửi `Right` cho tay phải thật | Thử trên app 29/11: dùng `Left` thì tay phải bị báo "hướng vào người" |
| J/Z: hình tay đúng, quỹ đạo sai → lỗi chuyển động | Trước đây lượt bị bỏ qua, người học không được nhắc |

Số liệu đều đo trên ảnh chụp sẵn (ASL-HG...), **chưa đo trên người dùng thật qua webcam**.

## 5. Việc còn lại (ưu tiên từ trên xuống)

1. **Bỏ chấm giả từ V2** ở FE `src/pages/S3Practice.tsx` (~dòng 349–359): khi AI trả `not_evaluated` +
   `unsupported_target`, FE gọi `mockClassify` (đúng ngẫu nhiên 45%) và **lưu vào BE** → làm hỏng số liệu
   "hay sai nhất" và dữ liệu thí nghiệm. Thay bằng nhận diện từ thật (`predictWord` + Holistic như
   `S7Game.tsx`) hoặc hiện "chưa chấm được từ này".
2. **Kiểm tra tay phải/trái**: chữ B bằng tay phải, lòng bàn tay hướng camera → không bị báo "xoay cổ
   tay… hướng vào người". Nếu bị: đặt `AI_TEMPLATE_HANDEDNESS=Left`. Thử vài lần bằng tay trái.
3. **Tô ngón sai** trên overlay `src/lib/vision.ts` bằng `feedbacks[0].highlight_landmarks`
   (cách vẽ trong HANDOFF_FEEDBACK.md). (Tùy chọn) hiện `descriptors` "Bạn: nắm tay · Mẫu: duỗi cả bốn ngón".
4. **Thử có kế hoạch + ghi log** để có số liệu người thật cho báo cáo: thêm chế độ ghi log trên AI (bật
   bằng biến môi trường, ghi landmark + kết quả ra JSONL) rồi cố ý làm sai theo bảng:

   | Luyện | Làm | Câu đúng phải nói |
   | --- | --- | --- |
   | B | tay A | duỗi 4 ngón |
   | S | tay A | đưa ngón cái lại gần ngón giữa, áp út, út |
   | U | tay V | khép ngón trỏ với ngón giữa |
   | H | tay U | xoay bàn tay để các ngón chỉ sang ngang |
   | J | giữ yên hình I | tay gần như đứng yên, hãy vẽ |
   | A, B, L, Y | làm đúng | không bị báo sai |

   Đo: tỷ lệ chỉ đúng thành phần, nói đúng ngón, báo sai oan.
5. **Nhóm chốt ngưỡng tăng cấp** (module: sai 3 lần; báo cáo: 2; FE mock: 1→2→3) rồi sửa
   `feedback/feedback_adaptation.py`.
6. **Cấp 2/3 chưa có nội dung từ AI** (`visual`, `steps` = null). Gợi ý: cấp 2 = khung xương mẫu
   (trung vị landmark 12 người, `scripts/multisigner_templates.py render`) vẽ chồng lên tay người học;
   cấp 3 = các bước làm từng phần.
7. **Merge** `chi/feedback-primary` vào `main` bằng PR khi đã thử xong mục 1–4.
8. Lỗi nhỏ FE/BE: J/Z bị ghi là "từ"; gợi ý "dễ nhầm 4/1/9" (model không nhận chữ số); chữ "WLASL";
   chữ Q dùng nhầm video P (BE `app/seed.py` `MEDIA_BY_LABEL`); từ V2 chưa có video.
9. Dữ liệu Collector (nếu có người gửi): tải các file `signora_*.json` từ Drive vào `data/collected/`
   (không commit), chạy `python -m scripts.collector_data --predict` (nhánh `chi/collector`).

Chưa làm được và lý do (ghi vào báo cáo phần giới hạn): vị trí so với đầu/ngực (màn chữ cái không có
landmark thân người); ngưỡng "10 cm" (landmark không có đơn vị thật); DTW cho ký hiệu động (thiếu chuỗi
mẫu từng từ); từ V2 chỉ biết đúng/sai.

## 6. Nhánh `Tuyen` (review 29/11): không merge

- Server không khởi động: `models/onnx_alphabet/preprocessing.py` bị định dạng lại → lệch checksum;
  `features/feature_extraction.py` import `mediapipe`, `scipy` (không có trong requirements).
- Tách từ commit cũ `dcb8261`: thiếu `/feedback`, model từ GestureSign, README mới của `main`.
- Mẫu chuẩn bị lật ngược tay phải: chữ A làm đúng bằng tay phải bị điểm hướng 46,7 thay vì 86,6.
- `/predict/landmarks` bắt buộc `handedness` (thiếu → 422); bỏ vị trí (44 đặc trưng) làm hỏng test.
- Commit kèm 26.000 ảnh dataset, ảnh debug, file 7,8 MB.
- Đáng giữ: ngưỡng theo MAD từng người; danh sách đặc trưng phân biệt từng cặp chữ (A/S…) để viết
  câu nhắc cho cặp dễ nhầm.

## 7. Nếu dùng Claude Code để làm tiếp

Mở thư mục repo, bảo Claude đọc `BAN_GIAO.md` và `HANDOFF_FEEDBACK.md` trước. Quy ước nhóm đã dùng:
không sửa thẳng code FE/BE của người khác trên `main`; làm trên nhánh riêng rồi PR (FE vào `thuong`,
BE vào `master`); không commit dữ liệu người tham gia (`data/collected/`).
