"""
Leaf gate (model B): a 2-class MobileNetV3 that answers "does this image contain a leaf?"

It runs on the RAW image, before background removal, because charts/screenshots/UI
carry their signal in the background — after rembg they collapse into an empty white
canvas and the gate goes blind.

Routing contract:
    p_leaf < GATE_THRESHOLD  -> caller returns category="bukan_daun" and stops
    p_leaf >= GATE_THRESHOLD -> caller continues to the 11-class herbal model

If the model file is missing the gate reports unavailable and the pipeline keeps
working exactly as before (no hard failure on deploy).
"""

import json
import os
from typing import Any, Dict, Optional, Tuple

from PIL import Image

from config import Config
from services.model_utils import ResizeWithPadding, load_torch_model

DEFAULT_GATE_CONFIG: Dict[str, Any] = {
    "class_names": ["leaf", "non_leaf"],
    "leaf_index": 0,
    "threshold": 0.5,
    "input": "raw",
    "input_size": 224,
    "architecture": "MobileNetV3-Small",
}

_GATE_BUNDLE: Optional[Tuple[Any, Any, Any]] = None
_GATE_LOAD_ATTEMPTED: bool = False
_GATE_CONFIG: Dict[str, Any] = dict(DEFAULT_GATE_CONFIG)


def _load_gate_config() -> Dict[str, Any]:
    """Reads models/gate_config.json, falling back to defaults on any problem."""
    config = dict(DEFAULT_GATE_CONFIG)

    path = Config.GATE_CONFIG_PATH
    if not path or not os.path.exists(path):
        return config

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            config.update({k: v for k, v in data.items() if v is not None})
    except Exception as e:
        print(f"[Gate] Failed reading gate config ({e}), using defaults.")

    return config


def resolve_threshold() -> float:
    """
    Threshold priority: GATE_THRESHOLD env (when explicitly set) -> gate_config.json -> 0.5.
    """
    raw = os.environ.get("GATE_THRESHOLD")
    if raw is not None:
        try:
            value = float(raw)
            if 0.0 < value < 1.0:
                return value
            print(f"[Gate] GATE_THRESHOLD must be between 0 and 1 (got {value}), ignoring.")
        except ValueError:
            print(f"[Gate] Invalid GATE_THRESHOLD '{raw}', ignoring.")

    try:
        value = float(_GATE_CONFIG.get("threshold", 0.5))
        if 0.0 < value < 1.0:
            return value
    except (TypeError, ValueError):
        pass

    return 0.5


def load_gate_model() -> Optional[Tuple[Any, Any, Any]]:
    """Loads the gate model once and caches it. Returns None when disabled/unavailable."""
    global _GATE_BUNDLE, _GATE_LOAD_ATTEMPTED, _GATE_CONFIG

    if _GATE_LOAD_ATTEMPTED:
        return _GATE_BUNDLE

    _GATE_LOAD_ATTEMPTED = True
    _GATE_CONFIG = _load_gate_config()

    if not Config.GATE_ENABLED:
        print("[Gate] Disabled via GATE_ENABLED=0.")
        return None

    path = Config.GATE_MODEL_PATH
    if not path or not os.path.exists(path):
        print(
            f"[Gate] Model not found at {path}. "
            "Gate disabled; pipeline falls back to the 11-class model only."
        )
        return None

    try:
        import torch
        import torchvision.transforms as transforms

        device = torch.device("cpu")
        model, source = load_torch_model(
            pt_path=path,
            jit_path=None,
            device=device,
            default_num_classes=len(_GATE_CONFIG.get("class_names", ["leaf", "non_leaf"])),
        )

        size = int(_GATE_CONFIG.get("input_size", 224) or 224)
        transform = transforms.Compose([
            ResizeWithPadding(target_size=size, fill_color=(255, 255, 255)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        _GATE_BUNDLE = (model, transform, device)
        print(f"[Gate] Loaded leaf gate from {source} (threshold={resolve_threshold()}).")
        return _GATE_BUNDLE
    except Exception as e:
        print(f"[Gate] Failed loading gate model: {e}. Gate disabled.")
        _GATE_BUNDLE = None
        return None


def get_gate_bundle() -> Optional[Tuple[Any, Any, Any]]:
    """Returns the cached gate bundle, loading it on first use."""
    if not _GATE_LOAD_ATTEMPTED:
        load_gate_model()
    return _GATE_BUNDLE


def is_available() -> bool:
    return get_gate_bundle() is not None


def predict_leaf_probability(img: Image.Image) -> Optional[Dict[str, Any]]:
    """
    Returns {"p_leaf": float, "threshold": float, "class_names": [...]} or None if unavailable.

    Uses a light 2-view average (original + horizontal flip) for stability without
    the cost of the 4-view TTA used by the herbal model.
    """
    bundle = get_gate_bundle()
    if bundle is None:
        return None

    model, transform, device = bundle

    try:
        import torch

        tensors = [
            transform(img),
            transform(img.transpose(Image.FLIP_LEFT_RIGHT)),
        ]
        batch = torch.stack(tensors).to(device)

        with torch.no_grad():
            logits = model(batch)
            probs = torch.nn.functional.softmax(logits, dim=1).mean(dim=0)

        leaf_index = int(_GATE_CONFIG.get("leaf_index", 0) or 0)
        if leaf_index < 0 or leaf_index >= probs.size(0):
            leaf_index = 0

        return {
            "p_leaf": float(probs[leaf_index].item()),
            "threshold": resolve_threshold(),
            "class_names": list(_GATE_CONFIG.get("class_names", [])),
        }
    except Exception as e:
        print(f"[Gate] Inference failed ({e}), skipping gate.")
        return None
