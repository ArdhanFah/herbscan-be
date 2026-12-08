import os
import json
import logging
import threading
from typing import Dict, Any, Optional, List

logger = logging.getLogger("firestore_service")

# Global Firestore DB client
db = None

_metadata_lock = threading.Lock()

METADATA_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "herbal_metadata.json",
)

def init_firebase():
    """
    Initialize Firebase Admin SDK if credentials exist.
    Looks for serviceAccountKey.json or FIREBASE_CREDENTIALS env var.
    """
    global db
    if db is not None:
        return db

    try:
        import firebase_admin
        from firebase_admin import credentials, firestore

        if not firebase_admin._apps:
            cred_path = os.environ.get(
                "FIREBASE_CREDENTIALS",
                os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "serviceAccountKey.json")
            )

            if os.path.exists(cred_path):
                cred = credentials.Certificate(cred_path)
                firebase_admin.initialize_app(cred)
                db = firestore.client()
                logger.info(f"[Firestore] Successfully initialized using {cred_path}")
            else:
                logger.warning(f"[Firestore] Key file not found at {cred_path}. Firestore features will run in fallback/offline mode.")
        else:
            db = firestore.client()
    except Exception as e:
        logger.warning(f"[Firestore] Failed to initialize Firebase Admin SDK: {e}")

    return db


def get_plant_from_firestore(class_id: str) -> Optional[Dict[str, Any]]:
    """
    Retrieve plant catalog data from Firestore 'plants' collection.
    """
    client = init_firebase()
    if client is None:
        return None

    try:
        doc_ref = client.collection("plants").document(class_id)
        doc = doc_ref.get()
        if doc.exists:
            return doc.to_dict()
    except Exception as e:
        logger.error(f"[Firestore] Error fetching plant {class_id}: {e}")

    return None


def get_all_plants() -> List[Dict[str, Any]]:
    """
    Retrieve all plant catalog data.
    Attempts Firestore 'plants' collection first, falls back to data/herbal_metadata.json.
    """
    client = init_firebase()
    if client is not None:
        try:
            docs = client.collection("plants").stream()
            plants = []
            for doc in docs:
                data = doc.to_dict()
                if "class_id" not in data:
                    data["class_id"] = doc.id
                plants.append(data)
            if plants:
                return plants
        except Exception as e:
            logger.error(f"[Firestore] Error fetching all plants from Firestore: {e}")

    # Fallback to local JSON
    metadata_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "herbal_metadata.json"
    )
    if os.path.exists(metadata_path):
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            plants = []
            for cid, info in data.items():
                item = dict(info)
                item["class_id"] = cid
                plants.append(item)
            return plants
        except Exception as e:
            logger.error(f"[Firestore] Error reading fallback metadata: {e}")

    return []


def get_plant_by_id(class_id: str) -> Optional[Dict[str, Any]]:
    """
    Retrieve plant catalog data for a single plant by class_id.
    Attempts Firestore first, falls back to data/herbal_metadata.json.
    """
    # 1. Try Firestore
    plant = get_plant_from_firestore(class_id)
    if plant:
        if "class_id" not in plant:
            plant["class_id"] = class_id
        return plant

    # 2. Try Fallback JSON
    metadata_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "herbal_metadata.json"
    )
    if os.path.exists(metadata_path):
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if class_id in data:
                item = dict(data[class_id])
                item["class_id"] = class_id
                return item
        except Exception as e:
            logger.error(f"[Firestore] Error reading fallback metadata: {e}")

    return None


def seed_catalog_from_json(json_path: str) -> bool:
    """
    Upload local herbal_metadata.json into Firestore 'plants' collection.
    """
    client = init_firebase()
    if client is None:
        logger.error("[Firestore] Cannot seed catalog: Firestore is not initialized.")
        return False

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        batch = client.batch()
        count = 0

        for class_id, plant_info in data.items():
            doc_ref = client.collection("plants").document(class_id)
            batch.set(doc_ref, plant_info)
            count += 1

        batch.commit()
        logger.info(f"[Firestore] Successfully seeded {count} plant catalog documents to Firestore.")
        return True
    except Exception as e:
        logger.error(f"[Firestore] Error seeding catalog: {e}")
        return False


# ──────────────────────────────────────
# Admin write operations (plants catalog)
# ──────────────────────────────────────

def _load_local_catalog() -> Dict[str, Any]:
    if not os.path.exists(METADATA_PATH):
        return {}
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def _save_local_catalog(data: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(METADATA_PATH), exist_ok=True)
    tmp_path = f"{METADATA_PATH}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp_path, METADATA_PATH)


def create_plant(class_id: str, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Tambah tanaman baru. Return None jika class_id sudah dipakai."""
    info = {k: v for k, v in payload.items() if k != "class_id"}

    if get_plant_by_id(class_id) is not None:
        return None

    client = init_firebase()
    if client is not None:
        try:
            client.collection("plants").document(class_id).set(info)
            return {"class_id": class_id, **info}
        except Exception as e:
            logger.error(f"[Firestore] Gagal menambah tanaman {class_id}: {e}")

    with _metadata_lock:
        catalog = _load_local_catalog()
        catalog[class_id] = info
        _save_local_catalog(catalog)
    return {"class_id": class_id, **info}


def update_plant(class_id: str, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Perbarui sebagian field tanaman. Return None jika tidak ditemukan."""
    existing = get_plant_by_id(class_id)
    if existing is None:
        return None

    updates = {k: v for k, v in payload.items() if k not in ("class_id", "id")}
    if not updates:
        return existing

    client = init_firebase()
    if client is not None:
        try:
            client.collection("plants").document(class_id).set(updates, merge=True)
        except Exception as e:
            logger.error(f"[Firestore] Gagal memperbarui tanaman {class_id}: {e}")

    # Selalu sinkronkan fallback lokal agar tetap konsisten.
    with _metadata_lock:
        catalog = _load_local_catalog()
        item = dict(catalog.get(class_id, {}))
        item.update(updates)
        catalog[class_id] = item
        _save_local_catalog(catalog)

    return {**existing, **updates, "class_id": class_id}


def delete_plant(class_id: str) -> bool:
    """Hapus tanaman dari katalog."""
    existing = get_plant_by_id(class_id)
    if existing is None:
        return False

    client = init_firebase()
    if client is not None:
        try:
            client.collection("plants").document(class_id).delete()
        except Exception as e:
            logger.error(f"[Firestore] Gagal menghapus tanaman {class_id}: {e}")

    with _metadata_lock:
        catalog = _load_local_catalog()
        if class_id in catalog:
            del catalog[class_id]
            _save_local_catalog(catalog)
    return True
