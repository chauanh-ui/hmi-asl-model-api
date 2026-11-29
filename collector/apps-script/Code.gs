/**
 * Nhận dữ liệu từ trang Signora Collector và lưu mỗi người tham gia thành một file JSON
 * trong thư mục Google Drive "Signora Collector data" của chủ script.
 *
 * Quyền: chỉ "drive.file" (script chỉ thấy file do chính nó tạo). Vì vậy dùng Drive API
 * (Advanced Service "Drive", v3) thay cho DriveApp, và nhớ mã thư mục, mã từng file trong
 * Script Properties thay vì tìm kiếm.
 *
 * Cách cài: xem apps-script/HUONG_DAN.md.
 */

const FOLDER_NAME = 'Signora Collector data';
const FOLDER_MIME = 'application/vnd.google-apps.folder';
const SCHEMA = 'signora-collector-v1';
const MAX_BYTES = 5 * 1024 * 1024;

function doPost(e) {
  const lock = LockService.getScriptLock();
  try {
    const raw = e && e.postData ? e.postData.contents : '';
    if (!raw || raw.length > MAX_BYTES) return reply({ ok: false, error: 'empty_or_too_large' });

    const data = JSON.parse(raw);
    if (data.schema !== SCHEMA || !Array.isArray(data.samples)) {
      return reply({ ok: false, error: 'bad_schema' });
    }
    const pid = String(data.participant || '').replace(/[^A-Za-z0-9_-]/g, '').slice(0, 16) || 'unknown';
    const part = String(data.part || '0').replace(/[^0-9]/g, '').slice(0, 4) || '0';
    const name = 'signora_' + pid + '_part' + part + '.json';

    lock.waitLock(20000);
    saveFile(name, raw);
    return reply({ ok: true, file: name, samples: data.samples.length });
  } catch (err) {
    return reply({ ok: false, error: String(err) });
  } finally {
    try { lock.releaseLock(); } catch (err) {}
  }
}

// Mở link /exec trên trình duyệt để kiểm tra script đã chạy.
function doGet() {
  return reply({ ok: true, service: 'signora-collector', folder: FOLDER_NAME });
}

// Cùng người + cùng phần thì ghi đè, để gửi lại không sinh file trùng.
function saveFile(name, raw) {
  const props = PropertiesService.getScriptProperties();
  const key = 'file:' + name;
  const blob = Utilities.newBlob(raw, 'application/json', name);
  const fileId = props.getProperty(key);
  if (fileId && exists(fileId)) {
    Drive.Files.update({}, fileId, blob);
    return fileId;
  }
  const file = Drive.Files.create({ name: name, mimeType: 'application/json', parents: [getFolderId()] }, blob);
  props.setProperty(key, file.id);
  return file.id;
}

function getFolderId() {
  const props = PropertiesService.getScriptProperties();
  const id = props.getProperty('folderId');
  if (id && exists(id)) return id;
  const folder = Drive.Files.create({ name: FOLDER_NAME, mimeType: FOLDER_MIME });
  props.setProperty('folderId', folder.id);
  return folder.id;
}

function exists(id) {
  try { return !Drive.Files.get(id, { fields: 'id,trashed' }).trashed; } catch (err) { return false; }
}

// Chạy một lần trong trình soạn thảo để cấp quyền và tạo thư mục.
function setup() {
  Logger.log('Thư mục: https://drive.google.com/drive/folders/' + getFolderId());
}

function reply(obj) {
  return ContentService.createTextOutput(JSON.stringify(obj)).setMimeType(ContentService.MimeType.JSON);
}
