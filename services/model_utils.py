"""
Shared PyTorch helpers for the HerbalScan classifiers.

Both the 11-class herbal model (model A) and the 2-class leaf gate (model B)
are MobileNetV3 backbones saved either as a plain state_dict or as TorchScript,
so the loading/building logic lives here to avoid duplication.
"""

import os
from typing import Any, Dict, Optional, Tuple

from PIL import Image


class ResizeWithPadding:
    """
    Resizes image maintaining aspect ratio and pads to target_size.
    Identical to training pipeline transform.
    """

    def __init__(self, target_size: int = 224, fill_color: Tuple[int, int, int] = (255, 255, 255)):
        self.target_size = target_size
        self.fill_color = fill_color

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        scale = self.target_size / max(w, h)
        new_w, new_h = int(w * scale), int(h * scale)
        img = img.resize((new_w, new_h), Image.LANCZOS)

        import torchvision.transforms.functional as TF

        pad_left = (self.target_size - new_w) // 2
        pad_top = (self.target_size - new_h) // 2
        pad_right = self.target_size - new_w - pad_left
        pad_bottom = self.target_size - new_h - pad_top

        return TF.pad(img, [pad_left, pad_top, pad_right, pad_bottom], fill=self.fill_color)


def infer_num_classes(state_dict: Dict[str, Any], default: int) -> int:
    """Reads the output width of the classifier head from a saved state_dict."""
    for key in ("classifier.6.weight", "classifier.3.weight", "fc.weight"):
        if key in state_dict:
            return state_dict[key].shape[0]
    return default


def infer_in_features(state_dict: Dict[str, Any]) -> int:
    """960 => MobileNetV3-Large, 576 => MobileNetV3-Small (or a custom head input)."""
    if "classifier.0.weight" in state_dict:
        return state_dict["classifier.0.weight"].shape[1]
    return 576


def build_mobilenet_model(state_dict: Dict[str, Any], num_classes: int) -> Any:
    """Builds a MobileNetV3 (Small or Large) matching the saved state_dict architecture."""
    import torch.nn as nn
    from torchvision import models

    in_features = infer_in_features(state_dict)

    try:
        if in_features == 960:
            model = models.mobilenet_v3_large(weights=None)
        else:
            model = models.mobilenet_v3_small(weights=None)
    except TypeError:
        if in_features == 960:
            model = models.mobilenet_v3_large(pretrained=False)
        else:
            model = models.mobilenet_v3_small(pretrained=False)

    classifier_keys = [k for k in state_dict if k.startswith("classifier.")]
    max_layer_idx = max(
        (int(k.split(".")[1]) for k in classifier_keys if k.split(".")[1].isdigit()),
        default=0,
    )

    if max_layer_idx >= 6:
        hidden_1 = state_dict["classifier.0.weight"].shape[0]
        hidden_2 = state_dict["classifier.3.weight"].shape[0]
        model.classifier = nn.Sequential(
            nn.Linear(in_features, hidden_1),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(hidden_1, hidden_2),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_2, num_classes),
        )
    else:
        hidden = state_dict["classifier.0.weight"].shape[0]
        model.classifier = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(hidden, num_classes),
        )

    model.load_state_dict(state_dict)
    return model


def load_torch_model(
    pt_path: str,
    jit_path: Optional[str],
    device: Any,
    default_num_classes: int,
) -> Tuple[Any, str]:
    """
    Loads a model from a state_dict .pt (preferred) or a TorchScript .pt.
    Returns (model, source_path) and raises if nothing could be loaded.
    """
    import torch

    errors = []

    if pt_path and os.path.exists(pt_path):
        try:
            loaded = torch.load(pt_path, map_location=device, weights_only=False)
            if isinstance(loaded, dict):
                num_classes = infer_num_classes(loaded, default_num_classes)
                model = build_mobilenet_model(loaded, num_classes)
            else:
                model = loaded
            model.eval()
            return model, pt_path
        except Exception as e:
            errors.append(f"{pt_path}: {e}")

    if jit_path and os.path.exists(jit_path):
        try:
            model = torch.jit.load(jit_path, map_location=device)
            model.eval()
            return model, jit_path
        except Exception as e:
            errors.append(f"{jit_path}: {e}")

    if errors:
        raise RuntimeError("; ".join(errors))
    raise FileNotFoundError(f"No model file found at {pt_path}")
