import json
import os
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

# ─────────────────────────────────────────────────────────────────────────────
# Path Configuration & Metadata Loading
# ─────────────────────────────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METADATA_PATH = os.path.join(BASE_DIR, "data", "herbal_metadata.json")
MODEL_PT_PATH = os.path.join(BASE_DIR, "models", "model_herbalscan.pt")
MODEL_JIT_PATH = os.path.join(BASE_DIR, "models", "model_herbalscan_jit.pt")
CLASS_NAMES_JSON = os.path.join(BASE_DIR, "models", "class_names.json")
CALIBRATION_PATH = os.path.join(BASE_DIR, "models", "calibration.json")

# Load metadata
with open(METADATA_PATH, "r", encoding="utf-8") as f:
    HERBAL_METADATA: Dict[str, Any] = json.load(f)

from services.firestore_service import get_plant_from_firestore, save_scan_history
from services.model_utils import ResizeWithPadding, load_torch_model
from config import Config

# Load class names (falling back to default classes if not generated yet)
if os.path.exists(CLASS_NAMES_JSON):
    with open(CLASS_NAMES_JSON, "r", encoding="utf-8") as f:
        CLASS_NAMES: List[str] = json.load(f)
else:
    CLASS_NAMES: List[str] = [
        "belimbing_wuluh", "jambu_biji", "jeruk_nipis", "kemangi",
        "lidah_buaya", "nangka", "pandan", "pepaya", "seledri", "sirih",
        "bukan_herbal"
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Temperature Scaling (post-hoc calibration)
# ─────────────────────────────────────────────────────────────────────────────

def load_temperature() -> float:
    """
    Resolves the softmax temperature used for calibrated confidence.

    Priority: MODEL_TEMPERATURE env var -> models/calibration.json -> 1.0 (uncalibrated).
    Only temperatures > 0 are accepted; anything else falls back to 1.0.
    """
    raw = os.environ.get("MODEL_TEMPERATURE")
    source = "env MODEL_TEMPERATURE"

    if raw is None and os.path.exists(CALIBRATION_PATH):
        try:
            with open(CALIBRATION_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            raw = data.get("temperature")
            source = CALIBRATION_PATH
        except Exception as e:
            print(f"[ML Service] Failed reading calibration file ({e}), using T=1.0.")

    if raw is None:
        return 1.0

    try:
        temperature = float(raw)
    except (TypeError, ValueError):
        print(f"[ML Service] Invalid temperature '{raw}', using T=1.0.")
        return 1.0

    if temperature <= 0:
        print(f"[ML Service] Temperature must be > 0 (got {temperature}), using T=1.0.")
        return 1.0

    print(f"[ML Service] Temperature scaling active: T={temperature} (from {source})")
    return temperature


TEMPERATURE: float = load_temperature()

# ─────────────────────────────────────────────────────────────────────────────
# Preprocessing Transforms
# ─────────────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────────────────
# Background Removal Utilities
# ─────────────────────────────────────────────────────────────────────────────

_REMBG_SESSION = None
_REMBG_LOADED = False


def _get_rembg_session():
    """Lazily loads and caches rembg session for background removal."""
    global _REMBG_SESSION, _REMBG_LOADED
    if _REMBG_LOADED:
        return _REMBG_SESSION
    _REMBG_LOADED = True
    try:
        from rembg import new_session
        _REMBG_SESSION = new_session(model_name="u2netp")
        print("[ML Service] rembg session initialized (u2netp) ✅")
    except ImportError:
        print("[ML Service] rembg not installed, fallback segmentation will be used.")
    except Exception as e:
        print(f"[ML Service] Error initializing rembg: {e}")
    return _REMBG_SESSION


def remove_background(img: Image.Image) -> Image.Image:
    """
    Removes image background using rembg (u2netp) and composites onto a white canvas.
    Disabled when Config.USE_BACKGROUND_REMOVAL is false (USE_BACKGROUND_REMOVAL=0).
    """
    if not Config.USE_BACKGROUND_REMOVAL:
        print("[ML Service] Background removal disabled (USE_BACKGROUND_REMOVAL=0), using raw image.")
        return img

    session = _get_rembg_session()
    if session is not None:
        try:
            from rembg import remove
            nobg = remove(img, session=session)
            if nobg.mode == "RGBA":
                bg = Image.new("RGB", nobg.size, (255, 255, 255))
                bg.paste(nobg, mask=nobg.split()[3])
                print("[ML Service] Background removed via rembg (u2netp) ✅")
                return bg
        except Exception as e:
            print(f"[ML Service] rembg removal failed ({e}), using raw image.")

    print("[ML Service] rembg not available, using raw original image.")
    return img


# ─────────────────────────────────────────────────────────────────────────────
# Model Loading & Initialization
# ─────────────────────────────────────────────────────────────────────────────

_ML_MODEL_BUNDLE: Optional[Tuple[Any, Any, Any]] = None
_MODEL_LOAD_ATTEMPTED: bool = False


def load_ml_model() -> Optional[Tuple[Any, Any, Any]]:
    """Loads PyTorch MobileNetV3 or TorchScript JIT model into memory."""
    global _ML_MODEL_BUNDLE, _MODEL_LOAD_ATTEMPTED
    _MODEL_LOAD_ATTEMPTED = True

    try:
        import torch
        import torchvision.transforms as transforms
    except ImportError as e:
        print(f"[ML Service WARNING] PyTorch not installed ({e}). Using Mock Classifier.")
        return None

    device = torch.device("cpu")
    transform = transforms.Compose([
        ResizeWithPadding(target_size=224, fill_color=(255, 255, 255)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    try:
        model, source = load_torch_model(
            pt_path=MODEL_PT_PATH,
            jit_path=MODEL_JIT_PATH,
            device=device,
            default_num_classes=len(CLASS_NAMES),
        )
    except Exception as e:
        print(f"[ML Service ERROR] Failed loading model: {e}")
        print("[ML Service INFO] No valid PyTorch model found in models/.")
        return None

    _ML_MODEL_BUNDLE = (model, transform, device)
    print(f"[ML Service SUCCESS] Loaded model ({source}).")
    return _ML_MODEL_BUNDLE


def get_ml_model_bundle() -> Optional[Tuple[Any, Any, Any]]:
    """Returns cached model bundle or loads it if not attempted yet."""
    global _ML_MODEL_BUNDLE, _MODEL_LOAD_ATTEMPTED
    if _ML_MODEL_BUNDLE is None and not _MODEL_LOAD_ATTEMPTED:
        load_ml_model()
    return _ML_MODEL_BUNDLE


# Initial load at import time
load_ml_model()


# ─────────────────────────────────────────────────────────────────────────────
# Inference & Prediction Logic
# ─────────────────────────────────────────────────────────────────────────────

def run_tta(
    model: Any,
    img: Image.Image,
    base_transform: Any,
    device: Any,
) -> Tuple[Any, Any]:
    """
    Runs Test-Time Augmentation (4 lightweight views) and returns (raw_logits, mean_logits).

    raw_logits has shape (n_views, n_classes) and is kept uncalibrated so the OOD guard
    can measure entropy/energy on the true model distribution. Calibration (T < 1)
    sharpens the distribution and would make out-of-distribution images look confident.
    """
    import torch

    augmented_tensors = [
        base_transform(img),
        base_transform(img.transpose(Image.FLIP_LEFT_RIGHT)),
        base_transform(img.rotate(10, resample=Image.BICUBIC, expand=False, fillcolor=(255, 255, 255))),
        base_transform(img.rotate(-10, resample=Image.BICUBIC, expand=False, fillcolor=(255, 255, 255))),
    ]

    batch = torch.stack(augmented_tensors).to(device)

    with torch.no_grad():
        raw_logits = model(batch)

    return raw_logits, raw_logits.mean(dim=0)


def calibrate_probs(mean_logits: Any, temperature: Optional[float] = None) -> Any:
    """Applies temperature scaling to mean logits, then softmax."""
    import torch

    if temperature is None:
        temperature = TEMPERATURE
    if temperature is None or temperature <= 0:
        temperature = 1.0

    return torch.nn.functional.softmax(mean_logits / temperature, dim=0)


def predict_with_tta(
    model: Any,
    img: Image.Image,
    base_transform: Any,
    device: Any,
    temperature: Optional[float] = None,
) -> Any:
    """Backwards-compatible wrapper returning calibrated, TTA-averaged probabilities."""
    _, mean_logits = run_tta(model, img, base_transform, device)
    return calibrate_probs(mean_logits, temperature)


def ood_diagnostics(mean_logits: Any) -> Dict[str, float]:
    """
    Computes distribution-shift indicators from UNCALIBRATED mean logits.

    entropy: Shannon entropy (nats) of softmax(logits). In-distribution herbal images
             measured <= 1.16; leaves_* negatives 1.57-1.98; charts ~2.10.
    energy:  negative log-sum-exp of logits, i.e. -logsumexp(logits).
             In-distribution herbal images measured <= -3.40 (down to -5.69);
             charts ~-2.66. A LESS negative value means more out-of-distribution.
    """
    import torch

    probs = torch.nn.functional.softmax(mean_logits, dim=0)
    entropy = float(-(probs * torch.log(probs + 1e-12)).sum().item())
    energy = float(-torch.logsumexp(mean_logits, dim=0).item())

    return {"entropy": entropy, "energy": energy}


def _empty_metadata(name: str) -> Dict[str, Any]:
    return {
        "name": name,
        "latin_name": "",
        "family": "",
        "description": "",
        "tag": [],
        "benefit": [],
        "recommendation": {},
        "youtube": "",
        "image": "",
    }


def _build_response(
    *,
    metadata: Dict[str, Any],
    class_id: str,
    category: str,
    is_herbal: bool,
    confidence: float,
    confidence_level: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assembles the API payload shared by accepted and rejected results."""
    benefits_list = metadata.get("benefits")
    if not benefits_list and "benefit" in metadata:
        benefits_list = [
            b.get("name", "") if isinstance(b, dict) else str(b)
            for b in metadata.get("benefit", [])
        ]

    usage_str = metadata.get("usage")
    if not usage_str and "recommendation" in metadata:
        rec = metadata.get("recommendation", {})
        usage_str = rec.get("description", "") if isinstance(rec, dict) else str(rec)

    response = {
        "name": metadata.get("name", ""),
        "latin_name": metadata.get("latin_name", ""),
        "family": metadata.get("family", ""),
        "is_herbal": is_herbal,
        "category": category,
        "kategori_id": metadata.get("kategori_id", category),
        "description": metadata.get("description", ""),
        "tag": metadata.get("tag", []),
        "benefit": metadata.get("benefit", []),
        "recommendation": metadata.get("recommendation", {}),
        "youtube": metadata.get("youtube", ""),
        "image": metadata.get("image", ""),
        "benefits": benefits_list or [],
        "usage": usage_str or "",
        "confidence": round(confidence, 4),
        "confidence_percent": int(confidence * 100),
        "confidence_level": confidence_level,
        "class_id": class_id,
        "is_real_model": True,
        "temperature": round(TEMPERATURE, 4),
        "ood_rejected": False,
        "ood_reasons": [],
        "reject_reason": None,
        "gate_score": None,
        "gate_threshold": None,
    }
    if extra:
        response.update(extra)
    return response


def predict_leaf(image_path: str) -> Dict[str, Any]:
    """
    Main entrypoint for leaf classification.

    Pipeline:
        1. Leaf gate (model B) on the RAW image -> reject when it is not a leaf at all.
        2. Background removal (rembg) -> white canvas.
        3. Herbal model (model A) with 4-view TTA + temperature scaling.
        4. OOD guard on RAW logits -> reject when entropy/energy are out of range.
        5. Metadata lookup and response assembly.
    """
    bundle = get_ml_model_bundle()
    if bundle is None:
        from services.mock_classifier import classify_leaf
        result = classify_leaf(image_path)
        result["note"] = "Model PyTorch belum dimuat (menggunakan Mock Classifier)"
        return result

    model, transform, device = bundle

    try:
        import torch

        img = Image.open(image_path).convert("RGB")

        # ── Step 1: leaf gate on the RAW image ──────────────────────────────
        gate_info = None
        if Config.GATE_ENABLED:
            from services import gate_service

            gate_info = gate_service.predict_leaf_probability(img)
            if gate_info is not None and gate_info["p_leaf"] < gate_info["threshold"]:
                p_leaf = gate_info["p_leaf"]
                print(
                    f"[ML Service] Gate rejected image (p_leaf={p_leaf:.3f} < "
                    f"{gate_info['threshold']:.2f})."
                )
                metadata = _empty_metadata("Bukan Daun")
                return _build_response(
                    metadata=metadata,
                    class_id="bukan_daun",
                    category="bukan_daun",
                    is_herbal=False,
                    # Gate confidence is not plant-classification accuracy. A
                    # rejected object must not be shown as a high-confidence
                    # herbal prediction by the client.
                    confidence=0.0,
                    confidence_level="low",
                    extra={
                        "description": "Objek pada gambar tidak terdeteksi sebagai daun.",
                        "reject_reason": "gate",
                        "gate_score": round(p_leaf, 4),
                        "gate_threshold": gate_info["threshold"],
                        "gate_rejection_confidence": round(1.0 - p_leaf, 4),
                        "confidence_available": False,
                        "confidence_display": "-",
                        "confidence_percent": None,
                    },
                )

        # ── Step 2: background removal, then model A ────────────────────────
        img = remove_background(img)

        raw_logits, mean_logits = run_tta(model, img, transform, device)
        probabilities = calibrate_probs(mean_logits)

        top_probs, top_indices = torch.topk(probabilities, k=min(3, probabilities.size(0)))
        confidence = top_probs[0].item()
        predicted_idx = top_indices[0].item()

        margin = (top_probs[0] - top_probs[1]).item() if top_probs.size(0) > 1 else 1.0

        if predicted_idx < len(CLASS_NAMES):
            predicted_class = CLASS_NAMES[predicted_idx]
        else:
            predicted_class = "bukan_herbal"

        clean_class_id = predicted_class.strip().lower().replace(" ", "_")

        # ── Step 3: OOD guard on uncalibrated logits ────────────────────────
        diagnostics = ood_diagnostics(mean_logits)
        ood_reasons: List[str] = []

        if Config.OOD_CHECK_ENABLED:
            if diagnostics["entropy"] > Config.OOD_ENTROPY_THRESHOLD:
                ood_reasons.append("high_entropy")
            if diagnostics["energy"] > Config.OOD_ENERGY_THRESHOLD:
                ood_reasons.append("high_energy")

        gate_extra = {
            "gate_score": round(gate_info["p_leaf"], 4) if gate_info else None,
            "gate_threshold": gate_info["threshold"] if gate_info else None,
        }

        if ood_reasons:
            print(
                f"[ML Service] OOD rejected ({', '.join(ood_reasons)}): "
                f"entropy={diagnostics['entropy']:.3f} energy={diagnostics['energy']:.3f} "
                f"candidate={clean_class_id}"
            )
            metadata = _empty_metadata("Tidak Dikenali")
            extra = {
                "description": "Gambar tidak cukup mirip dengan daun herbal yang dikenali.",
                "reject_reason": "ood",
                "ood_rejected": True,
                "ood_reasons": ood_reasons,
                "candidate_class_id": clean_class_id,
                "candidate_confidence": round(confidence, 4),
                "entropy": round(diagnostics["entropy"], 4),
                "energy": round(diagnostics["energy"], 4),
                "confidence_available": False,
                "confidence_display": "-",
                "confidence_percent": None,
            }
            extra.update(gate_extra)
            return _build_response(
                metadata=metadata,
                class_id="tidak_dikenali",
                category="tidak_dikenali",
                is_herbal=False,
                confidence=0.0,
                confidence_level="low",
                extra=extra,
            )

        # Confidence thresholds
        confidence_level = "high"
        if confidence < 0.40:
            confidence_level = "medium"
        if confidence < 0.20:
            confidence_level = "low"

        # Log Top-3 results
        top3_info = [
            (
                CLASS_NAMES[top_indices[i].item()]
                if top_indices[i].item() < len(CLASS_NAMES)
                else "?",
                round(top_probs[i].item() * 100, 1),
            )
            for i in range(min(3, len(top_probs)))
        ]
        print(f"[ML Service] Top-3: {top3_info} | Margin: {margin:.3f} | Level: {confidence_level}")

        # Try Firestore catalog first, fallback to local JSON
        plant_info = get_plant_from_firestore(clean_class_id)
        if plant_info is None:
            plant_info = HERBAL_METADATA.get(clean_class_id, HERBAL_METADATA.get("bukan_herbal"))

        plant_info = plant_info or {}

        if clean_class_id == "bukan_herbal":
            category = "daun_non_herbal"
            is_herbal = False
        else:
            category = "daun_herbal"
            is_herbal = bool(plant_info.get("is_herbal", True))

        extra = {
            "entropy": round(diagnostics["entropy"], 4),
            "energy": round(diagnostics["energy"], 4),
        }
        extra.update(gate_extra)

        return _build_response(
            metadata=plant_info,
            class_id=clean_class_id,
            category=category,
            is_herbal=is_herbal,
            confidence=confidence,
            confidence_level=confidence_level,
            extra=extra,
        )
    except Exception as e:
        print(f"[ML Service] Error predicting leaf: {e}")
        from services.mock_classifier import classify_leaf
        result = classify_leaf(image_path)
        result["note"] = f"Terjadi kesalahan inferensi ({str(e)}), fallback ke Mock Classifier."
        return result
