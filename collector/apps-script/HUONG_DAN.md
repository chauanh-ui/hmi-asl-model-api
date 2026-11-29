# Nơi nhận dữ liệu (Google Apps Script)

**Đã cài:** project Apps Script "Signora Collector" (tài khoản Google của Chi), Web app:

```
https://script.google.com/macros/s/AKfycbxlIUWYslRdwhvxCgjp7Z7Ic9UAPVeOUjG48zJvR2HTg9pvM1c5lLWkBE43n4bCrJ0X/exec
```

Link này đã gắn vào `SUBMIT_URL` trong `index.html`. Dữ liệu về thư mục **Signora Collector data**
trong Google Drive (tìm "Signora Collector data" trong Drive). Mỗi người tham gia là một file
`signora_<mã>_part0.json`, gửi lại thì ghi đè cùng file.

## Quyền

Script chỉ xin quyền `drive.file`: **chỉ thấy và sửa file do chính nó tạo**, không đọc được file khác
trong Drive. Vì quyền hẹp này, script dùng Drive API (Advanced Service "Drive" v3) thay cho DriveApp,
và nhớ mã thư mục, mã từng file trong Script Properties thay vì tìm theo tên.

"Ai có link cũng gửi được" chỉ cho phép *gửi* dữ liệu vào. Không ai đọc được thư mục qua link này.
Script từ chối dữ liệu sai định dạng hoặc lớn hơn 5 MB.

## Cài lại từ đầu (nếu cần)

1. https://script.google.com → **New project**.
2. Project Settings → bật **Show "appsscript.json" manifest file**. Dán [appsscript.json](appsscript.json)
   và [Code.gs](Code.gs) vào hai file tương ứng, lưu.
3. Chọn hàm `setup`, bấm **Run**, cấp quyền (Advanced → Go to … (unsafe) → Allow). Log in ra link thư mục.
4. **Deploy → New deployment → Web app** (cấu hình tự lấy từ manifest: Execute as Me, Anyone). Copy URL
   vào `SUBMIT_URL` trong `index.html`.

Sửa `Code.gs` sau khi deploy: **Deploy → Manage deployments → Edit → Version: New version** để giữ
nguyên link. Thu xong, tắt bằng **Manage deployments → Archive**.

## Lấy dữ liệu về

Mở thư mục **Signora Collector data** trong Drive, chọn tất cả, **Download**. Giải nén vào
`hmi-asl-model-api/data/collected/` rồi:

```powershell
python -m scripts.collector_data data/collected/ --predict
```
