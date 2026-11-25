"""Fixed EchoNet-Dynamic LV segmentation inference."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class SegmentationResult:
    masks: np.ndarray
    frame_confidence: np.ndarray
    model_sha256: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _largest_component(mask: np.ndarray) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    if count <= 1:
        return np.zeros_like(mask, dtype=bool)
    component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == component


def build_model(weights_path: Path, device: str):
    import torch
    import torchvision

    try:
        model = torchvision.models.segmentation.deeplabv3_resnet50(
            weights=None, weights_backbone=None, aux_loss=False
        )
    except TypeError:  # torchvision used by the original release
        model = torchvision.models.segmentation.deeplabv3_resnet50(
            pretrained=False, pretrained_backbone=False, aux_loss=False
        )
    model.classifier[-1] = torch.nn.Conv2d(
        model.classifier[-1].in_channels,
        1,
        kernel_size=model.classifier[-1].kernel_size,
    )
    checkpoint = torch.load(str(weights_path), map_location="cpu")
    state = checkpoint["state_dict"]
    state = {
        (key.removeprefix("module.")): value
        for key, value in state.items()
    }
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model


def segment_frames(
    frames: np.ndarray,
    *,
    weights_path: Path,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    device: str,
    batch_size: int = 32,
) -> SegmentationResult:
    """Return largest-component masks using the frozen official checkpoint."""
    import torch

    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
        raise ValueError("frames must be uint8 RGB [time,height,width,3]")
    if any(value <= 0 for value in std):
        raise ValueError("normalization standard deviation must be positive")
    model = build_model(weights_path, device)
    array = frames.astype(np.float32).transpose(0, 3, 1, 2)
    array -= np.asarray(mean, dtype=np.float32).reshape(1, 3, 1, 1)
    array /= np.asarray(std, dtype=np.float32).reshape(1, 3, 1, 1)
    masks: list[np.ndarray] = []
    confidence: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(array), batch_size):
            batch = torch.from_numpy(array[start : start + batch_size]).to(device)
            logits = model(batch)["out"][:, 0]
            probabilities = torch.sigmoid(logits).cpu().numpy()
            raw_masks = logits.gt(0).cpu().numpy()
            for probability, raw_mask in zip(probabilities, raw_masks):
                mask = _largest_component(raw_mask)
                masks.append(mask)
                signed = np.where(mask, probability, 1.0 - probability)
                confidence.append(np.asarray(float(np.mean(signed)), dtype=np.float32))
    return SegmentationResult(
        masks=np.stack(masks).astype(bool),
        frame_confidence=np.asarray(confidence, dtype=np.float32),
        model_sha256=sha256_file(weights_path),
    )
