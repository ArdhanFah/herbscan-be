# HerbalScan API

Backend REST API untuk identifikasi tanaman herbal dari foto daun. Menerima upload gambar, menjalankan klasifikasi (MobileNetV3 + background removal), lalu mengembalikan data tanaman dalam format JSON. Frontend terpisah (Flutter).

---

## Stack

| Layer | Teknologi |
|---|---|
| Web Framework | FastAPI + Uvicorn (ASGI) |
| Inference | PyTorch, TorchVision (MobileNetV3-Large) |
| Background Removal | rembg (u2netp) |
| Image Processing | Pillow, NumPy |
| Database | Firebase Firestore (opsional, fallback ke JSON lokal) |
| Templating | — (JSON API only) |

Dependensi lengkap ada di [`requirements.txt`](requirements.txt).

---

## Struktur Proyek

```
HerbalScan2/
├── main.py                     # Entry point FastAPI + routes
├── config.py                   # Konfigurasi (upload, CORS, dsb)
├── requirements.txt
├── Dockerfile
├── data/
│   └── herbal_metadata.json    # Katalog tanaman (fallback offline)
├── models/
│   ├── model_herbalscan.pt     # Bobot PyTorch (MobileNetV3)
│   ├── model_herbalscan_jit.pt # Bobot TorchScript (fallback)
│   └── class_names.json        # Urutan label kelas
├── services/
│   ├── ml_service.py           # Preprocessing + inferensi + TTA
│   ├── firestore_service.py    # Integrasi Firestore
│   └── mock_classifier.py      # Fallback bila model gagal dimuat
├── training/                   # Script & notebook training (Colab)
│   ├── train_colab.ipynb       # Notebook training MobileNetV3-Large
│   ├── prepare_bukan_herbal.py # Generate dataset "bukan_herbal" sintetis
│   └── download_bukan_herbal.py# Download foto non-herbal (Kaggle)
├── seed_firestore.py           # Upload katalog ke Firestore
└── uploads/                    # File gambar hasil upload
```

---

## Menjalankan

### 1. Lokal (conda)

```bash
conda create -n herbalscan python=3.11 -y
conda activate herbalscan
pip install -r requirements.txt

cd HerbalScan2
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Server berjalan di `http://localhost:8000`.

### 2. Lokal (venv)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 3. Docker

```bash
docker build -t herbalscan2 .
docker run --rm -p 8000:8000 herbalscan2
```

Image memakai base CUDA sehingga otomatis memakai GPU bila tersedia, dan tetap jalan di CPU-only.

---

## Environment Variables

| Variabel | Default | Keterangan |
|---|---|---|
| `UPLOAD_FOLDER` | `./uploads` | Direktori penyimpanan gambar upload |
| `MAX_CONTENT_LENGTH` | `16777216` (16 MB) | Batas ukuran upload (byte) |
| `CORS_ORIGINS` | `*` | Daftar origin dipisah koma, atau `*` untuk semua |
| `PUBLIC_BASE_URL` | *(kosong)* | Base URL absolut untuk `image_url` (mis. `https://api.example.com`) |
| `FIREBASE_CREDENTIALS` | `./serviceAccountKey.json` | Path kredensial Firebase Admin |
| `PORT` | `8000` | Port server (dipakai Dockerfile) |
| `WEB_CONCURRENCY` | `1` | Jumlah worker uvicorn (Dockerfile) |

Jika `FIREBASE_CREDENTIALS` tidak ada, Firestore otomatis nonaktif dan API memakai `data/herbal_metadata.json`.

---

## Endpoints

Base URL: `http://localhost:8000`

| Method | Path | Deskripsi |
|---|---|---|
| `GET` | `/` | Info API + daftar endpoint |
| `GET` | `/health` | Liveness probe (`{"status": "ok"}`) |
| `GET` | `/api/plants` | Katalog semua tanaman herbal (mendukung `?search=...`) |
| `GET` | `/api/plants/{class_id}` | Detail 1 tanaman berdasarkan ID (misal `/api/plants/sirih`) |
| `POST` | `/api/classify` | Upload gambar → hasil klasifikasi (JSON) |
| `GET` | `/uploads/{filename}` | Mengambil file gambar hasil upload |
| `GET` | `/docs` | Swagger UI (otomatis dari FastAPI) |
| `GET` | `/redoc` | ReDoc API documentation |

### `POST /api/classify`

`Content-Type: multipart/form-data`

| Field | Tipe | Wajib | Keterangan |
|---|---|---|---|
| `image` | file | Ya | JPG, JPEG, PNG, atau WebP (maks 16 MB) |
| `user_id` | string | Tidak | ID pengguna; alternatif via header `X-User-ID` |

**Contoh request:**

```bash
curl -X POST http://localhost:8000/api/classify \
  -F "image=@daun.jpg" \
  -F "user_id=user-123"
```

**Contoh response `200`:**

```json
{
  "name": "Sirih",
  "latin_name": "Piper betle",
  "family": "Piperaceae",
  "is_herbal": true,
  "description": "Tanaman merambat dengan daun berbentuk hati...",
  "benefits": ["Antiseptik", "Antibakteri"],
  "usage": "Daun direbus lalu airnya diminum...",
  "confidence": 0.755,
  "confidence_percent": 75,
  "confidence_level": "high",
  "class_id": "sirih",
  "is_real_model": true,
  "image_url": "http://localhost:8000/uploads/e9cf6bfee81a4d469206eea94cebcafa.jpg",
  "scan_id": "AbCdEf123456"
}
```

`confidence_level`: `high` (≥ 0.40), `medium` (< 0.40), `low` (< 0.20).

`scan_id` hanya ada bila Firestore aktif.

**Error response:**

| Status | Body | Penyebab |
|---|---|---|
| `400` | `{"error": "Tidak ada file gambar yang diunggah."}` | Field `image` kosong |
| `400` | `{"error": "Format file tidak didukung. Gunakan JPG, PNG, atau WebP."}` | Ekstensi tidak diizinkan |
| `413` | `{"error": "Ukuran file terlalu besar. Maksimal 16 MB."}` | Melebihi batas upload |
| `404` | `{"error": "Endpoint tidak ditemukan."}` | Path tidak ada |
| `500` | `{"error": "Terjadi kesalahan server."}` | Error internal |

---

## Katalog Firestore (opsional)

Untuk memakai Firestore sebagai sumber katalog tanaman:

1. Letakkan `serviceAccountKey.json` di root proyek.
2. Jalankan seeding:

```bash
python seed_firestore.py
```

Data akan diunggah dari `data/herbal_metadata.json` ke koleksi `plants`. Setiap scan tersimpan ke koleksi `scans`.
