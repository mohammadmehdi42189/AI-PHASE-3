from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from sign_language.model import build_model


@dataclass(frozen=True)
class ModelBundle:
    model: nn.Module
    class_names: tuple[str, ...]
    image_size: tuple[int, int]
    mean: tuple[float, float, float]
    standard_deviation: tuple[float, float, float]
    device: torch.device
    architecture: str


def select_device(requested: str) -> torch.device:
    normalized = requested.casefold()
    if normalized != "auto":
        return torch.device(normalized)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_class_names(path: Path | None, payload: Any = None) -> tuple[str, ...]:
    if path is not None:
        values = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(values, dict):
            values = values.get("classes") or values.get("class_names")
        if not isinstance(values, list) or not values:
            raise ValueError("The classes file must contain a non-empty JSON list")
        return tuple(str(value) for value in values)
    if isinstance(payload, dict):
        values = payload.get("class_names") or payload.get("classes") or payload.get("labels")
        if isinstance(values, dict):
            values = [values[str(index)] if str(index) in values else values[index] for index in range(len(values))]
        if isinstance(values, (list, tuple)) and values:
            return tuple(str(value) for value in values)
    default_path = Path(__file__).resolve().parents[1] / "classes.json"
    return tuple(json.loads(default_path.read_text(encoding="utf-8")))


def normalize_image_size(value: Any, fallback: int) -> tuple[int, int]:
    if isinstance(value, int):
        return value, value
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return int(value[0]), int(value[1])
    return fallback, fallback


def normalize_triplet(value: Any, fallback: tuple[float, float, float]) -> tuple[float, float, float]:
    if isinstance(value, (list, tuple)) and len(value) == 3:
        return tuple(float(item) for item in value)
    return fallback


def extract_state_dict(payload: Any) -> dict[str, torch.Tensor] | None:
    if not isinstance(payload, dict):
        return None
    for key in ("model_state_dict", "state_dict", "weights"):
        value = payload.get(key)
        if isinstance(value, dict):
            return value
    if payload and all(isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in payload.items()):
        return payload
    return None


def clean_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    cleaned = {}
    for key, value in state_dict.items():
        normalized = key
        for prefix in ("module.", "model."):
            if normalized.startswith(prefix):
                normalized = normalized[len(prefix) :]
                break
        cleaned[normalized] = value
    return cleaned


def output_class_count(state_dict: dict[str, torch.Tensor]) -> int | None:
    candidates = []
    for key, value in state_dict.items():
        if value.ndim == 2 and key.endswith("weight"):
            candidates.append((key, int(value.shape[0])))
    if not candidates:
        return None
    return candidates[-1][1]


def model_output(logits: Any) -> torch.Tensor:
    if isinstance(logits, torch.Tensor):
        return logits
    if isinstance(logits, dict):
        for key in ("logits", "output", "predictions"):
            if isinstance(logits.get(key), torch.Tensor):
                return logits[key]
    if isinstance(logits, (list, tuple)) and logits and isinstance(logits[0], torch.Tensor):
        return logits[0]
    raise TypeError("The model output must contain a tensor of logits")


def validate_model_output(model: nn.Module, image_size: tuple[int, int], class_count: int, device: torch.device) -> None:
    sample = torch.zeros(1, 3, image_size[0], image_size[1], device=device)
    with torch.inference_mode():
        logits = model_output(model(sample))
    if logits.ndim != 2 or logits.shape[0] != 1 or logits.shape[1] != class_count:
        raise ValueError(
            f"Model output shape {tuple(logits.shape)} does not match the {class_count} configured classes"
        )


def try_load_torchscript(path: Path, device: torch.device) -> nn.Module | None:
    try:
        return torch.jit.load(str(path), map_location=device)
    except (RuntimeError, ValueError, OSError):
        return None


def load_model_bundle(
    checkpoint_path: Path,
    classes_path: Path | None = None,
    architecture: str = "auto",
    image_size: int = 64,
    device_name: str = "auto",
    allow_unsafe_checkpoint: bool = False,
) -> ModelBundle:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    device = select_device(device_name)
    scripted_model = try_load_torchscript(checkpoint_path, device)
    if scripted_model is not None:
        class_names = load_class_names(classes_path)
        model = scripted_model.to(device).eval()
        resolved_size = image_size, image_size
        validate_model_output(model, resolved_size, len(class_names), device)
        return ModelBundle(
            model=model,
            class_names=class_names,
            image_size=resolved_size,
            mean=(0.0, 0.0, 0.0),
            standard_deviation=(1.0, 1.0, 1.0),
            device=device,
            architecture="torchscript",
        )

    load_arguments = {"map_location": "cpu"}
    try:
        payload = torch.load(checkpoint_path, weights_only=not allow_unsafe_checkpoint, **load_arguments)
    except TypeError:
        payload = torch.load(checkpoint_path, **load_arguments)

    if isinstance(payload, nn.Module):
        if not allow_unsafe_checkpoint:
            raise ValueError("Full-module checkpoints require --allow-unsafe-checkpoint")
        class_names = load_class_names(classes_path)
        model = payload.to(device).eval()
        resolved_size = image_size, image_size
        validate_model_output(model, resolved_size, len(class_names), device)
        return ModelBundle(
            model=model,
            class_names=class_names,
            image_size=resolved_size,
            mean=(0.0, 0.0, 0.0),
            standard_deviation=(1.0, 1.0, 1.0),
            device=device,
            architecture=payload.__class__.__name__,
        )

    state_dict = extract_state_dict(payload)
    if state_dict is None:
        raise ValueError("Checkpoint does not contain a TorchScript model or a supported state dictionary")
    class_names = load_class_names(classes_path, payload)
    cleaned = clean_state_dict(state_dict)
    detected_count = output_class_count(cleaned)
    if detected_count is not None and detected_count != len(class_names):
        raise ValueError(
            f"Checkpoint output count {detected_count} does not match {len(class_names)} class names"
        )
    metadata = payload if isinstance(payload, dict) else {}
    resolved_architecture = architecture if architecture != "auto" else str(metadata.get("architecture", "residual_cnn"))
    dropout = float(metadata.get("dropout", 0.35))
    model = build_model(resolved_architecture, len(class_names), dropout)
    try:
        model.load_state_dict(cleaned, strict=True)
    except RuntimeError as error:
        raise ValueError(
            "Checkpoint architecture is incompatible. Export Phase 2 as TorchScript or provide matching architecture metadata"
        ) from error
    resolved_size = normalize_image_size(metadata.get("image_size"), image_size)
    mean = normalize_triplet(metadata.get("mean"), (0.0, 0.0, 0.0))
    standard_deviation = normalize_triplet(metadata.get("std"), (1.0, 1.0, 1.0))
    if any(value <= 0 for value in standard_deviation):
        raise ValueError("All standard deviation values must be positive")
    model = model.to(device).eval()
    validate_model_output(model, resolved_size, len(class_names), device)
    return ModelBundle(
        model=model,
        class_names=class_names,
        image_size=resolved_size,
        mean=mean,
        standard_deviation=standard_deviation,
        device=device,
        architecture=resolved_architecture,
    )
