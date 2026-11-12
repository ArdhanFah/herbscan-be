"""
Scrape foto daun real (dunia liar) untuk 10 kelas herbal HerbalScan.

Tujuan: menambah data foto latar bervariasi / pencahayaan nyata agar model
tidak hanya jago pada dataset sintetis, tapi juga foto asli dari HP.

Sumber: mesin pencari gambar via `icrawler` (Bing/Google/Baidu) dan
fallback `ddgs` (DuckDuckGo Images). Tidak butuh API key.

CARA PAKAI:
  pip install icrawler ddgs

  # Lihat kelas & query yang akan dipakai (tanpa download)
  python scrape_herbal_dataset.py --dry-run

  # Scrape semua 10 kelas, 150 foto/kelas, engine Bing (default)
  python scrape_herbal_dataset.py

  # Kelas tertentu saja, engine lain
  python scrape_herbal_dataset.py --classes sirih kemangi --engine google

  # Tambah foto non-herbal (kelas 'bukan_herbal')
  python scrape_herbal_dataset.py --include-non-herbal

  # Bersihkan duplikat saja dari folder hasil yang sudah ada
  python scrape_herbal_dataset.py --dedupe-only

Filter otomatis (aktif default):
  1. Anti-buah — menolak hasil yang jelas berupa buah/bunga (URL/nama file
     mengandung 'fruit', 'buah', 'berry', 'bunga', dst. tanpa kata daun) dan
     menambah kata negatif '-fruit -buah -flower -bunga' ke query mesin pencari.
  2. Anti-watermark — menolak gambar dari situs stok foto (dreamstime,
     shutterstock, alamy, adobe stock, dll.) yang hampir pasti ber-watermark.

Matikan dengan --allow-fruit / --allow-stock jika hasil terlalu sedikit.

Output:
  training/scraped_dataset/<kelas>/*.jpg     → gambar bersih (dedup, RGB)
  training/scraped_dataset/manifest.jsonl    → log sumber tiap gambar
  training/scraped_dataset/_rejected/        → file gagal validasi (audit)
"""
import os
import sys
import json
import time
import argparse
import hashlib
import shutil
import random
from pathlib import Path
from datetime import datetime

try:
    from PIL import Image
    import numpy as np
except ImportError:
    print("❌ Butuh Pillow & numpy: pip install Pillow numpy")
    sys.exit(1)

HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE / "scraped_dataset"
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff")

# ─────────────────────────────────────────────────────────────────────────────
# Filter anti-buah: buang gambar yang jelas menampilkan buah/bunga, bukan daun.
# Heuristik: jika URL/nama file mengandung kata buah TAPI tidak ada kata daun → tolak.
# ─────────────────────────────────────────────────────────────────────────────
LEAF_HINTS = ("leaf", "leaves", "leaflet", "foliage", "daun")
FRUIT_HINTS = (
    "fruit", "buah", "berry", "berries", "seed", "biji", "pod", "ripe",
    "harvest", "flower", "bunga", "blossom", "petal",
)
# Kata negatif yang ditempel ke query mesin pencari (dukung operator '-').
NEGATIVE_QUERY_TERMS = ("-fruit", "-buah", "-flower", "-bunga")

# ─────────────────────────────────────────────────────────────────────────────
# Filter anti-watermark / stok foto: buang gambar dari situs stock photo
# (dreamstime, shutterstock, dll.) yang hampir pasti ber-watermark.
# ─────────────────────────────────────────────────────────────────────────────
STOCK_HINTS = (
    "dreamstime", "shutterstock", "istockphoto", "gettyimages", "alamy",
    "123rf", "stock.adobe", "adobestock", "depositphotos", "freepik",
    "vecteezy", "canstockphoto", "bigstock", "pond5", "colourbox",
    "agefotostock", "stockphoto", "vectorstock", "graphicriver",
    "watermark", "watermarked",
)
# Kata yang biasanya muncul di URL preview stok (tapi jangan terlalu agresif).
WATERMARK_HINTS = ("preview", "/comp/", "-comp-", "thumb_", "preview_")

# ─────────────────────────────────────────────────────────────────────────────
# Query per kelas (Indonesia + ilmiah + Inggris, fokus daun)
# ─────────────────────────────────────────────────────────────────────────────
CLASS_QUERIES = {
    "belimbing_wuluh": ["daun belimbing wuluh", "Averrhoa bilimbi leaf", "belimbing wuluh tree leaves"],
    "jambu_biji": ["daun jambu biji", "Psidium guajava leaf", "guava leaves plant"],
    "jeruk_nipis": ["daun jeruk nipis", "Citrus aurantiifolia leaf", "key lime leaves"],
    "kemangi": ["daun kemangi", "Ocimum basilicum leaf", "basil leaves plant"],
    "lidah_buaya": ["daun lidah buaya", "Aloe vera leaf", "aloe vera leaves plant"],
    "nangka": ["daun nangka", "Artocarpus heterophyllus leaf", "jackfruit tree leaves"],
    "pandan": ["daun pandan", "Pandanus amaryllifolius leaf", "pandan leaves"],
    "pepaya": ["daun pepaya", "Carica papaya leaf", "papaya leaves plant"],
    "seledri": ["daun seledri", "Apium graveolens leaf", "celery leaves plant"],
    "sirih": ["daun sirih", "Piper betle leaf", "betel leaves plant"],
}

NON_HERBAL_QUERIES = {
    "bukan_herbal": [
        "random object photo", "meja kayu", "lantai keramik", "kucing", "makanan indonesia",
        "pemandangan jalan", "keyboard laptop", "bunga hias pot", "tangan manusia", "tembok rumah",
    ],
}

# ─────────────────────────────────────────────────────────────────────────────
# Utilitas gambar
# ─────────────────────────────────────────────────────────────────────────────

def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash(img, hash_size=8):
    """Difference hash 8x8 → array bool (64 bit). Untuk deteksi near-duplicate."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.LANCZOS)
    arr = np.asarray(gray, dtype=np.int16)
    return arr[:, 1:] > arr[:, :-1]


def is_near_duplicate(h, hashes, threshold=3):
    for prev in hashes:
        if int(np.count_nonzero(h != prev)) <= threshold:
            return True
    return False


def looks_like_fruit(text):
    """True jika teks (URL/nama file) mengarah ke buah/bunga, bukan daun."""
    t = (text or "").lower()
    if not any(h in t for h in FRUIT_HINTS):
        return False
    return not any(h in t for h in LEAF_HINTS)


def is_stock_or_watermark(text):
    """True jika teks (URL/nama file) berasal dari situs stok foto ber-watermark."""
    t = (text or "").lower()
    if any(h in t for h in STOCK_HINTS):
        return True
    return any(h in t for h in WATERMARK_HINTS)


def validate_and_load(path, min_size):
    """Buka gambar, cek valid & resolusi. Return (img_rgb, w, h) atau None."""
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im = im.convert("RGB")
            w, h = im.size
            if min(w, h) < min_size:
                return None
            return im, w, h
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Engine: icrawler (Bing / Google / Baidu)
# ─────────────────────────────────────────────────────────────────────────────

def crawl_icrawler(engine, query, dest_dir, max_num, min_size, filter_fruit=True, filter_stock=True):
    try:
        from icrawler.builtin import BingImageCrawler, GoogleImageCrawler, BaiduImageCrawler
        from icrawler.downloader import ImageDownloader
    except ImportError:
        print("❌ icrawler belum terinstall: pip install icrawler")
        return 0

    crawler_cls = {
        "bing": BingImageCrawler,
        "google": GoogleImageCrawler,
        "baidu": BaiduImageCrawler,
    }[engine]

    if filter_fruit:
        query = f"{query} {' '.join(NEGATIVE_QUERY_TERMS)}"

    class FilteredImageDownloader(ImageDownloader):
        """Tolak gambar stok/ber-watermark sebelum disimpan ke disk."""

        def keep_file(self, task, response, **kwargs):
            if filter_stock and is_stock_or_watermark(task.get("file_url", "")):
                return False
            return super().keep_file(task, response, **kwargs)

    dest_dir.mkdir(parents=True, exist_ok=True)
    crawler = crawler_cls(
        feeder_threads=1,
        parser_threads=2,
        downloader_threads=4,
        downloader_cls=FilteredImageDownloader,
        storage={"root_dir": str(dest_dir)},
    )
    try:
        crawler.crawl(keyword=query, max_num=max_num, min_size=min_size, file_idx_offset=0)
    except Exception as e:
        print(f"    ⚠️  icrawler error [{query}]: {e}")
    return len([f for f in dest_dir.iterdir() if f.suffix.lower() in IMAGE_EXTS])


# ─────────────────────────────────────────────────────────────────────────────
# Engine: ddgs (DuckDuckGo Images)
# ─────────────────────────────────────────────────────────────────────────────

def _ddgs_client():
    try:
        from ddgs import DDGS
        return DDGS
    except ImportError:
        try:
            from duckduckgo_search import DDGS
            return DDGS
        except ImportError:
            return None


def crawl_ddgs(query, dest_dir, max_num, timeout=10, filter_fruit=True, filter_stock=True):
    DDGS = _ddgs_client()
    if DDGS is None:
        print("❌ ddgs belum terinstall: pip install ddgs")
        return 0

    import urllib.request
    dest_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    try:
        with DDGS() as ddgs:
            results = list(ddgs.images(query, max_results=max_num))
    except Exception as e:
        print(f"    ⚠️  ddgs search error [{query}]: {e}")
        return 0

    for i, r in enumerate(results):
        url = r.get("image") or r.get("url")
        if not url:
            continue
        meta = f"{url} {r.get('title', '')}"
        if filter_stock and is_stock_or_watermark(meta):
            continue
        if filter_fruit and looks_like_fruit(meta):
            continue
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            ext = os.path.splitext(url.split("?")[0])[1].lower()
            if ext not in IMAGE_EXTS:
                ext = ".jpg"
            out = dest_dir / f"ddgs_{i:04d}{ext}"
            with open(out, "wb") as f:
                f.write(data)
            saved += 1
        except Exception:
            continue
        time.sleep(0.05)
    return saved


# ─────────────────────────────────────────────────────────────────────────────
# Post-processing: validasi + dedup + rename
# ─────────────────────────────────────────────────────────────────────────────

def process_class(class_name, tmp_dir, out_dir, min_size, manifest, resize):
    out_dir.mkdir(parents=True, exist_ok=True)
    rejected_dir = out_dir.parent / "_rejected" / class_name
    rejected_dir.mkdir(parents=True, exist_ok=True)

    existing = sorted(f for f in out_dir.iterdir() if f.suffix.lower() in IMAGE_EXTS)
    seen_md5 = set()
    seen_hash = []
    for f in existing:
        seen_md5.add(md5_of(f))
        img, _, _ = validate_and_load(f, min_size)
        if img is not None:
            seen_hash.append(dhash(img))

    next_idx = len(existing)
    kept, dup, bad = 0, 0, 0

    for src in sorted(tmp_dir.rglob("*")):
        if not src.is_file() or src.suffix.lower() not in IMAGE_EXTS:
            continue

        loaded = validate_and_load(src, min_size)
        if loaded is None:
            bad += 1
            try:
                shutil.copy2(src, rejected_dir / f"bad_{bad:04d}{src.suffix.lower()}")
            except Exception:
                pass
            continue
        img, w, h = loaded

        m = md5_of(src)
        if m in seen_md5:
            dup += 1
            continue
        hh = dhash(img)
        if is_near_duplicate(hh, seen_hash):
            dup += 1
            continue

        seen_md5.add(m)
        seen_hash.append(hh)

        if resize and max(w, h) > resize:
            scale = resize / max(w, h)
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

        dest = out_dir / f"{class_name}_{next_idx:05d}.jpg"
        img.save(dest, "JPEG", quality=92)
        next_idx += 1
        kept += 1

        manifest.write(json.dumps({
            "class": class_name,
            "file": dest.name,
            "src_name": src.name,
            "width": img.size[0],
            "height": img.size[1],
            "md5": m,
            "time": datetime.now().isoformat(timespec="seconds"),
        }) + "\n")

    shutil.rmtree(tmp_dir, ignore_errors=True)
    return kept, dup, bad


def dedupe_existing(out_dir, min_size):
    """Bersihkan duplikat pada folder hasil yang sudah ada."""
    total_removed = 0
    for class_dir in sorted(p for p in out_dir.iterdir() if p.is_dir() and not p.name.startswith("_")):
        files = sorted(f for f in class_dir.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        seen_md5, seen_hash, removed = set(), [], 0
        for f in files:
            img, _, _ = validate_and_load(f, min_size)
            if img is None:
                f.unlink(missing_ok=True)
                removed += 1
                continue
            m = md5_of(f)
            hh = dhash(img)
            if m in seen_md5 or is_near_duplicate(hh, seen_hash):
                f.unlink(missing_ok=True)
                removed += 1
                continue
            seen_md5.add(m)
            seen_hash.append(hh)
        total_removed += removed
        print(f"  {class_dir.name:18s} → hapus {removed} duplikat/invalid (sisa {len(files) - removed})")
    return total_removed


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Scrape foto daun real untuk dataset HerbalScan")
    parser.add_argument("--classes", nargs="+", default=None,
                        help="Subset kelas (default: semua 10 kelas herbal)")
    parser.add_argument("--engine", choices=["bing", "google", "baidu", "ddgs"], default="bing")
    parser.add_argument("--max-per-class", type=int, default=150,
                        help="Target foto baru per kelas (default: 150)")
    parser.add_argument("--per-query", type=int, default=None,
                        help="Max hasil per query (default: otomatis dari target)")
    parser.add_argument("--min-size", type=int, default=224,
                        help="Resolusi minimum sisi terpendek (default: 224)")
    parser.add_argument("--resize", type=int, default=1024,
                        help="Downscale agar sisi terpanjang <= N px (0=nonaktif, default: 1024)")
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--include-non-herbal", action="store_true",
                        help="Ikut scrape kelas 'bukan_herbal'")
    parser.add_argument("--dedupe-only", action="store_true",
                        help="Hanya bersihkan duplikat di output, tanpa download")
    parser.add_argument("--allow-fruit", dest="filter_fruit", action="store_false",
                        help="Nonaktifkan filter anti-buah (default: filter aktif)")
    parser.add_argument("--allow-stock", dest="filter_stock", action="store_false",
                        help="Nonaktifkan filter anti-watermark/stok foto (default: filter aktif)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Tampilkan query tanpa download")
    args = parser.parse_args()

    out_dir = Path(args.output)
    resize = args.resize if args.resize and args.resize > 0 else None

    queries_map = dict(CLASS_QUERIES)
    if args.include_non_herbal:
        queries_map.update(NON_HERBAL_QUERIES)

    if args.classes:
        unknown = [c for c in args.classes if c not in queries_map]
        if unknown:
            print(f"❌ Kelas tidak dikenal: {unknown}")
            print(f"   Pilihan: {list(queries_map)}")
            sys.exit(1)
        queries_map = {k: queries_map[k] for k in args.classes}

    print("=" * 64)
    print("HERBALSCAN — Scrape Foto Daun Real (Dunia Liar)")
    print("=" * 64)
    print(f"Engine       : {args.engine}")
    print(f"Kelas        : {len(queries_map)}")
    print(f"Target/kelas : {args.max_per_class}")
    print(f"Filter buah  : {'aktif' if args.filter_fruit else 'nonaktif'}")
    print(f"Filter stok  : {'aktif' if args.filter_stock else 'nonaktif'}")
    print(f"Output       : {out_dir}")
    print("=" * 64)

    if args.dedupe_only:
        if not out_dir.exists():
            print(f"❌ Output tidak ada: {out_dir}")
            sys.exit(1)
        print("\nMembersihkan duplikat...")
        n = dedupe_existing(out_dir, args.min_size)
        print(f"✅ Total {n} file dihapus.")
        return

    if args.dry_run:
        suffix = f"  (mesin: + {' '.join(NEGATIVE_QUERY_TERMS)})" if args.filter_fruit else ""
        for cls, qs in queries_map.items():
            print(f"\n{cls}:")
            for q in qs:
                print(f"  - {q}{suffix}")
        print(f"\n(total {sum(len(q) for q in queries_map.values())} query)")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = out_dir / "_tmp"
    tmp_root.mkdir(exist_ok=True)

    per_query = args.per_query or max(20, args.max_per_class // max(1, len(next(iter(queries_map.values())))))
    min_size = (args.min_size, args.min_size)

    summary = {}
    for cls, queries in queries_map.items():
        print(f"\n🌿 {cls}  ({len(queries)} query × ~{per_query})")
        tmp_dir = tmp_root / cls
        tmp_dir.mkdir(parents=True, exist_ok=True)

        for q in queries:
            q_tmp = tmp_dir / hashlib.md5(q.encode()).hexdigest()[:8]
            if args.engine == "ddgs":
                n = crawl_ddgs(q, q_tmp, per_query, filter_fruit=args.filter_fruit, filter_stock=args.filter_stock)
            else:
                n = crawl_icrawler(args.engine, q, q_tmp, per_query, min_size,
                                   filter_fruit=args.filter_fruit, filter_stock=args.filter_stock)
            print(f"    · {q:38s} → {n} file")
            time.sleep(random.uniform(0.5, 1.5))

        manifest_path = out_dir / "manifest.jsonl"
        with open(manifest_path, "a", encoding="utf-8") as mf:
            kept, dup, bad = process_class(cls, tmp_dir, out_dir / cls, args.min_size, mf, resize)
        summary[cls] = kept
        print(f"  ✅ {cls:18s} +{kept} baru | {dup} duplikat | {bad} invalid")

    shutil.rmtree(tmp_root, ignore_errors=True)

    print("\n" + "=" * 64)
    print("RINGKASAN")
    print("=" * 64)
    grand = 0
    for cls, n in summary.items():
        class_total = len([f for f in (out_dir / cls).iterdir() if f.suffix.lower() in IMAGE_EXTS]) if (out_dir / cls).exists() else 0
        grand += n
        print(f"  {cls:18s} +{n:4d} baru  (total {class_total})")
    print(f"\n  Total foto baru: {grand}")
    print(f"  Manifest       : {out_dir / 'manifest.jsonl'}")
    print("\nLangkah selanjutnya:")
    print("  1. Review visual folder scraped_dataset/<kelas>/ — buang yang salah label.")
    print("  2. python scrape_herbal_dataset.py --dedupe-only   # bersihkan sisa duplikat")
    print("  3. Gabungkan ke dataset training (dataset_extracted/<kelas>/) lalu retrain di Colab.")


if __name__ == "__main__":
    main()
