# IndoVIS — Backend

Sistem monitoring & penghitungan kendaraan berbasis YOLOv8. Backend ini
menangani deteksi & tracking kendaraan dari stream kamera (RTSP/video file),
lalu mengirim hasilnya ke frontend.

## Requirements

- Python 3.10+ (cek versi: `python --version`)
- pip
- (Opsional, buat performa lebih baik) GPU NVIDIA + CUDA, kalau tidak ada
  tetap jalan pakai CPU tapi lebih lambat

## Instalasi

### 1. Clone repo

```bash
git clone https://github.com/sabarateguh04/indoviz_be.git
cd indoviz_be
```

### 2. Buat virtual environment

Dibuat sekali aja per project (dari root folder `indoviz_be`):

```bash
python -m venv venv
```

**Aktifkan** (wajib dilakukan tiap kali buka terminal baru sebelum kerja di
project ini — venv otomatis OFF lagi tiap sesi terminal baru, itu normal):
- **Windows (PowerShell)**: `venv\Scripts\activate`
- **Windows (CMD)**: `venv\Scripts\activate.bat`
- **Linux/Mac**: `source venv/bin/activate`

Prompt terminal akan berubah ada `(venv)` di depan kalau berhasil, contoh:
```
(venv) PS C:\...\indoviz_be>
```
Selama `(venv)` masih keliatan, semua `pip install` & `python ...` otomatis
pakai environment ini, terisolasi dari Python global di komputer.

**Kalau PowerShell menolak dengan error "execution of scripts is disabled"**,
jalankan sekali ini (run as admin), lalu ulangi `venv\Scripts\activate`:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

**Buat matiin venv** (kalau sudah selesai / mau pindah ke project lain):
```bash
deactivate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Siapkan model YOLOv8

File `yolov8n.pt` dan `yolov8s.pt` tidak ikut di-clone (di-`.gitignore`).

**Kalau punya file model-nya**: copy manual `yolov8n.pt` dan `yolov8s.pt` ke
folder root project ini (sejajar dengan `main.py`).

**Kalau belum punya**: download otomatis dari Ultralytics (jalankan dari
root folder project ini, biar filenya nongkrong sejajar sama `main.py`) —

```bash
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt'); YOLO('yolov8s.pt')"
```

**Pilihan model YOLOv8** (ganti sesuai spek GPU yang menjalankan server ini):

| Model | Ukuran | Cocok buat |
|---|---|---|
| `yolov8n` | 6MB | Perangkat lemah (edge device/Raspberry Pi) |
| `yolov8s` | 22MB | Real-time banyak stream sekaligus, GPU menengah |
| `yolov8m` | ~50MB | **Rekomendasi kalau pakai GPU RTX 3060 ke atas** — akurasi lebih baik, tetap real-time buat 1-4 stream |
| `yolov8l` | ~87MB | 1-2 stream, prioritas akurasi maksimal |

Download model lain (misal `yolov8m`) dengan cara yang sama:
```bash
python -c "from ultralytics import YOLO; YOLO('yolov8m.pt')"
```
Lalu ganti baris load model di `detector.py`/`stream_manager.py` (biasanya
`YOLO('yolov8n.pt')`) jadi `YOLO('yolov8m.pt')`.

### 5. Konfigurasi (kalau ada)

<!-- TODO: isi kalau project ini butuh file .env, misal path/URL RTSP kamera,
     koordinat zone deteksi, port server, dll. Contoh:

Buat file `.env` di root project:
```
RTSP_URL_CAM1=rtsp://...
DETECTION_PORT=8000
```
-->

### 6. Jalankan server

<!-- TODO: pastikan command ini sesuai isi main.py kamu. Kalau main.py
     punya blok `if __name__ == "__main__": uvicorn.run(...)`, pakai
     opsi A. Kalau tidak, pakai opsi B (command uvicorn standar). -->

**Opsi A:**
```bash
python main.py
```

**Opsi B** (kalau opsi A tidak jalan):
```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Server siap kalau muncul log semacam `Application startup complete` /
`Uvicorn running on http://...`.

## Struktur Project

```
detector.py         <- logic deteksi & tracking kendaraan (YOLOv8)
main.py              <- entry point server (FastAPI)
storage.py           <- penyimpanan hasil deteksi/count
stream_manager.py    <- pengelolaan koneksi stream kamera (RTSP/video)
requirements.txt     <- daftar dependency Python
yolov8n.pt/yolov8s.pt <- model weight YOLOv8 (tidak ikut di-git, lihat step 4)
```

## Troubleshooting

- **`ModuleNotFoundError`** — pastikan virtual environment aktif (`(venv)`
  muncul di prompt) sebelum `pip install` maupun sebelum run server.
- **Model YOLO gagal dimuat** — cek `yolov8n.pt`/`yolov8s.pt` ada di root
  folder, bukan di dalam subfolder.
- **Stream kamera tidak konek** — cek URL RTSP masih aktif & bisa diakses
  dari jaringan komputer yang menjalankan server ini.