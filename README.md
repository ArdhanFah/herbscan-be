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
│   ├── model_herbalscan.pt     # Bobot PyTorch (MobileNetV3-Large, 11 kelas)
│   ├── model_herbalscan_jit.pt # Bobot TorchScript (fallback)
│   ├── class_names.json        # Urutan label kelas
│   ├── calibration.json        # Temperature scaling
│   ├── gate_leaf.pt            # (opsional) Bobot leaf gate (MobileNetV3-Small, 2 kelas)
│   └── gate_config.json        # (opsional) Konfigurasi + threshold gate
├── services/
│   ├── ml_service.py           # Preprocessing + inferensi + TTA + OOD guard
│   ├── gate_service.py         # Leaf gate (model B) + fallback bila belum ada
│   ├── model_utils.py          # Helper load/build MobileNetV3 (dipakai 2 model)
│   ├── firestore_service.py    # Integrasi Firestore
│   └── mock_classifier.py      # Fallback bila model gagal dimuat
├── training/                   # Script & notebook training (Colab)
│   ├── train_colab.ipynb       # Notebook training model 11 kelas
│   ├── train_gate_colab.ipynb  # Notebook training leaf gate (2 kelas)
│   ├── prepare_bukan_herbal.py # Generate dataset "bukan_herbal" sintetis
│   └── download_bukan_herbal.py# Download foto non-herbal (Kaggle)
├── seed_firestore.py           # Upload katalog ke Firestore
├── static/
│   └── plants/                 # Gambar statis katalog tanaman (ikut di-commit ke Git)
└── uploads/                    # File gambar hasil upload user (di-ignore Git)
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
| `APP_ENV` | `development` | Mode aplikasi (`development` atau `production`) |
| `CORS_ORIGINS` | `*` (dev) / *(kosong di prod)* | Daftar domain origin dipisah koma (mis. `https://herbalscan.app,https://admin.herbalscan.app`). **Jangan gunakan `*` di produksi.** |
| `RATE_LIMIT_CLASSIFY` | `10/minute` | Batas request per IP untuk `POST /api/classify` |
| `ADMIN_API_KEY` | `herbalscan-admin-dev` | Kunci header `X-Admin-Key` untuk semua endpoint tulis admin. **Wajib diganti di production.** |
| `PUBLIC_BASE_URL` | *(kosong)* | Base URL absolut untuk `image_url` (mis. `https://api.example.com`) |
| `FIREBASE_CREDENTIALS` | `./serviceAccountKey.json` | Path kredensial Firebase Admin |
| `USE_BACKGROUND_REMOVAL` | `true` | `false`/`0` untuk mematikan rembg (gambar mentah langsung ke model) |
| `MODEL_TEMPERATURE` | dari `models/calibration.json` | Override temperature scaling. `1.0` = confidence belum terkalibrasi |
| `GATE_ENABLED` | `true` | Aktifkan leaf gate (model B) sebelum model 11 kelas |
| `GATE_MODEL_PATH` | `./models/gate_leaf.pt` | Path model gate 2 kelas. Jika tidak ada, gate dilewati (pipeline tetap jalan) |
| `GATE_CONFIG_PATH` | `./models/gate_config.json` | Konfigurasi gate (nama kelas, `leaf_index`, threshold) |
| `GATE_THRESHOLD` | dari `gate_config.json` (fallback `0.5`) | Batas `p_leaf`; di bawah ini gambar dianggap **bukan daun** |
| `OOD_CHECK_ENABLED` | `true` | Aktifkan guard out-of-distribution pada logits mentah model 11 kelas |
| `OOD_ENTROPY_THRESHOLD` | `1.5` | Entropy di atas ini → `tidak_dikenali` (herbal terukur ≤ 0.87) |
| `OOD_ENERGY_THRESHOLD` | `-3.0` | Energy (`-logsumexp`) di atas ini → `tidak_dikenali` (herbal terukur ≤ -3.84) |
| `PORT` | `8000` | Port server (dipakai Dockerfile) |
| `WEB_CONCURRENCY` | `1` | Jumlah worker uvicorn (Dockerfile) |

Jika `FIREBASE_CREDENTIALS` tidak ada (atau Firestore tidak dapat dihubungi), API otomatis memakai `data/herbal_metadata.json` untuk katalog tanaman.

Untuk deployment produksi, atur environment variable `APP_ENV=production` dan tentukan domain yang diizinkan secara eksplisit, misalnya:

```bash
export APP_ENV=production
export CORS_ORIGINS="https://herbalscan.app,https://admin.herbalscan.app"
```

---

## Endpoints

Base URL: `http://localhost:8000`

| Method | Path | Deskripsi |
|---|---|---|
| `GET` | `/` | Info API + daftar endpoint |
| `GET` | `/health` | Liveness probe (`{"status": "ok"}`) |
| `GET` | `/api/plants` | Katalog semua tanaman herbal (mendukung `?search=...`) |
| `GET` | `/api/plants/popular` | Tanaman paling sering dipindai (`?limit=5`) + `scan_count` |
| `GET` | `/api/plants/{class_id}` | Detail 1 tanaman berdasarkan ID (misal `/api/plants/sirih`) |
| `GET` | `/api/articles` | Daftar artikel (`?search=`, `?category=`, `?featured=`, `?limit=`, `?offset=`) |
| `GET` | `/api/articles/{article_id}` | Detail artikel |
| `GET` | `/api/scans` | Riwayat pindai (`?device_id=`, `?limit=`, `?offset=`, `?herbal_only=`) |
| `DELETE` | `/api/scans/{scan_id}` | Hapus 1 riwayat (butuh `device_id` yang cocok atau `X-Admin-Key`) |
| `DELETE` | `/api/scans` | Hapus semua riwayat perangkat, atau seluruhnya dengan `X-Admin-Key` |
| `GET` | `/api/dashboard` | **Agregat beranda**: statistik + riwayat + tanaman populer + artikel (`?device_id=`) |
| `GET` | `/api/dashboard/summary` | Ringkasan statistik dashboard (`?device_id=`) |
| `POST/PUT/DELETE` | `/api/admin/articles` | CRUD artikel (header `X-Admin-Key`) |
| `POST/PUT/DELETE` | `/api/admin/plants` | CRUD tanaman (header `X-Admin-Key`) |
| `POST` | `/api/admin/plants/{class_id}/image` | Upload gambar tanaman (header `X-Admin-Key`) |
| `GET` | `/static/plants/{filename}` | Mengambil gambar statis katalog tanaman (misal `/static/plants/jahe.jpg`) |
| `POST` | `/api/classify` | Upload gambar → hasil klasifikasi (JSON), rate limit `10/menit` per IP |
| `GET` | `/uploads/{filename}` | Mengambil file gambar hasil upload |
| `GET` | `/docs` | Swagger UI (otomatis dari FastAPI) |
| `GET` | `/redoc` | ReDoc API documentation |

### Artikel, Riwayat Scan & Dashboard

- Artikel disimpan di Firestore collection `articles`; tanpa Firebase otomatis memakai `data/articles.json`.
- Foto artikel disimpan di `static/articles/` dan disajikan lewat `/static/articles/{filename}`. Field `source_url`/`source_name` dipakai aplikasi untuk menampilkan tautan ke artikel asli.
- Riwayat scan disimpan di Firestore collection `scans`; tanpa Firebase memakai `data/scans.json`.
- `POST /api/classify` menerima field opsional `device_id` (multipart). Jika diisi, hasil otomatis masuk riwayat scan dan respons mendapat `scan_id`.
- `GET /api/dashboard` menggabungkan seluruh data beranda dalam satu respons:
  `summary` (statistik), `recent_scans`, `popular_plants`, `featured_articles`,
  dan `latest_articles`. Query opsional: `device_id`, `recent_limit`,
  `popular_limit`, `article_limit`.
- `GET /api/dashboard/summary` tetap tersedia untuk klien lama dan
  mengembalikan `plants_total`, `articles_total`, `total_scans`, `scans_today`,
  `scans_week`, `scans_herbal`, `unique_plants_scanned`, `top_plants`, dan
  `recent_scans`.
- Endpoint tulis admin wajib menyertakan header `X-Admin-Key: <ADMIN_API_KEY>`.

#### Kontrak data Beranda (Flutter)

Beranda Flutter memakai `GET /api/dashboard` sebagai sumber utama. Bila
request gagal (offline), aplikasi otomatis memakai riwayat lokal, katalog, dan
artikel yang sudah dimuat sebelumnya.

| Bagian Beranda | Field pada `GET /api/dashboard` |
|---|---|
| Kartu statistik | `summary.total_scans`, `summary.scans_today`, `summary.scans_week`, `summary.scans_herbal`, `summary.unique_plants_scanned`, `summary.herbal_plants_total`, `summary.articles_total` |
| Riwayat Pindai Terakhir | `recent_scans[]`: `plant_name`, `latin_name`, `confidence_percent`, `created_at`, `image_url`, `benefits`, `description` |
| Daun Herbal Popular | `popular_plants[]`: `class_id`, `name`, `latin_name`, `tag`, `image_url`, `is_herbal`, `scan_count` |
| Artikel Pilihan | `featured_articles[]` dan `latest_articles[]`: `id`, `title`, `description`, `category`, `author_name`, `image_url`, `content`, `source_url`, `source_name`, `is_featured`, `time_ago` |

Endpoint terpisah (`GET /api/scans`, `GET /api/plants/popular`,
`GET /api/articles`, `GET /api/plants`) tetap tersedia untuk halaman lain.

Catatan:

- `benefits` dan `description` pada riwayat diambil dari katalog saat endpoint dibaca, sehingga tetap muncul setelah riwayat disinkronkan dari server.
- `time_ago` dihitung dari `created_at` dalam bahasa Indonesia.
- `scan_count` baru terisi setelah model asli aktif; selama mock classifier dipakai, nilainya 0 dan daftar populer memakai urutan katalog.

Contoh:

```bash
curl -X POST http://localhost:8000/api/classify \
  -F "image=@daun.jpg" -F "device_id=device-123"

curl "http://localhost:8000/api/scans?device_id=device-123"
curl "http://localhost:8000/api/dashboard?device_id=device-123"
curl "http://localhost:8000/api/dashboard/summary?device_id=device-123"

curl -X POST http://localhost:8000/api/admin/articles \
  -H "X-Admin-Key: herbalscan-admin-dev" \
  -H "Content-Type: application/json" \
  -d '{"title":"Judul Artikel","category":"Tips Dokter","content":"Isi artikel..."}'
```


### `POST /api/classify`

`Content-Type: multipart/form-data`

| Field | Tipe | Wajib | Keterangan |
|---|---|---|---|
| `image` | file | Ya | JPG, JPEG, PNG, atau WebP valid (cek ekstensi, magic bytes, & integritas gambar; maks 16 MB) |

**Contoh request:**

```bash
curl -X POST http://localhost:8000/api/classify \
  -F "image=@daun.jpg"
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
  "category": "daun_herbal",
  "is_real_model": true,
  "ood_rejected": false,
  "reject_reason": null,
  "gate_score": 0.9987,
  "entropy": 0.4043,
  "energy": -4.4205,
  "image_url": "http://localhost:8000/uploads/e9cf6bfee81a4d469206eea94cebcafa.jpg"
}
```

`confidence_level`: `high` (≥ 0.40), `medium` (< 0.40), `low` (< 0.20).

Endpoint ini dibatasi rate limit (default `10` request per menit per IP). Jika melewati batas, server membalas `429 Too Many Requests`.

### Routing dua model

Pipeline klasifikasi menjalankan dua model secara berurutan:

```
gambar raw ──> [Gate / model B: daun vs bukan daun]  ──> bukan daun? STOP
                        │ ya (daun)
                        v
              [rembg + model A: 11 kelas]  ──> entropy/energy OOD? STOP
                        │ lolos
                        v
                    hasil normal
```

Field respons yang terkait:

| Field | Nilai | Keterangan |
|---|---|---|
| `category` | `daun_herbal` / `daun_non_herbal` / `bukan_daun` / `tidak_dikenali` | Kategori hasil |
| `reject_reason` | `gate` / `ood` / `null` | `gate` = bukan daun; `ood` = daun tapi tidak dikenali |
| `gate_score` | `0.0–1.0` | `p_leaf` dari model B (`null` jika gate tidak aktif) |
| `entropy`, `energy` | float | Diagnostik OOD dari logits mentah |

Catatan:
- Model B menerima **gambar raw** (bukan hasil rembg) karena latar gambar chart/screenshot
  menyimpan sinyal penting. Model A tetap menerima hasil rembg.
- Jika `models/gate_leaf.pt` belum ada, gate otomatis dilewati dan respons tetap seperti semula.
- Model gate dilatih lewat `training/train_gate_colab.ipynb` (terpisah dari notebook model 11 kelas).

**Error response:**

| Status | Body | Penyebab |
|---|---|---|
| `400` | `{"error": "Tidak ada file gambar yang diunggah."}` | Field `image` kosong |
| `400` | `{"error": "Format file tidak didukung. Gunakan JPG, PNG, atau WebP."}` | Ekstensi tidak diizinkan |
| `400` | `{"error": "Isi file tidak valid. Pastikan file benar-benar gambar JPG, PNG, atau WebP."}` | Magic bytes file bukan JPG/PNG/WebP asli |
| `400` | `{"error": "File gambar rusak atau korup dan tidak dapat diproses."}` | File gambar korup/tidak dapat dibuka |
| `413` | `{"error": "Ukuran file terlalu besar. Maksimal 16 MB."}` | Melebihi batas upload |
| `404` | `{"error": "Endpoint tidak ditemukan."}` | Path atau resource (`plant`) tidak ada |
| `429` | `{"error": "Terlalu banyak permintaan. Silakan coba lagi nanti."}` | Melebihi batas rate limit `/api/classify` |
| `500` | `{"error": "Terjadi kesalahan server."}` | Error internal |

---

## Katalog Firestore (opsional)

Untuk memakai Firestore sebagai sumber katalog tanaman:

1. Letakkan `serviceAccountKey.json` di root proyek.
2. Jalankan seeding:

```bash
python seed_firestore.py
```

Data akan diunggah dari `data/herbal_metadata.json` ke koleksi `plants`.
