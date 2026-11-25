"""Inference operations retained from the original model implementation."""

from __future__ import annotations
import torch
from ..transformer.patchify import VAE_SCALE

_TILE_FRAMES = 48
_TILE_OVERLAP = 24

def _check_video_shape(video: torch.Tensor) -> None:
    if video.ndim != 5:
        raise ValueError(f"expected (B,3,F,H,W), got {tuple(video.shape)}")
    _, _, f, h, w = video.shape
    if (f - 1) % VAE_SCALE[0] != 0:
        raise ValueError(f"frames must satisfy (F-1) % 8 == 0, got F={f}")
    if h % VAE_SCALE[1] or w % VAE_SCALE[2]:
        raise ValueError(f"H,W must be divisible by 32, got H={h} W={w}")

class VideoVAE:
    @torch.inference_mode()
    def encode(self, video: torch.Tensor) -> torch.Tensor:
        """(B,3,F,H,W) pixels in [-1,1] -> (B,128,F',H',W') normalized latent
        (returned float32 on CPU, ready to cache / patchify)."""
        _check_video_shape(video)
        x = video.to(self.device, self.dtype)
        return self.encoder(x).float().cpu()

    @torch.inference_mode()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """(B,128,F',H',W') latent -> (B,3,F,H,W) pixels in ~[-1,1] (float32,
        CPU). Temporal-only tiling (no spatial tiling) to avoid boundary
        artifacts."""
        from omni_reason._vendor.ltx.model.video_vae.tiling import (  # noqa: PLC0415
            TemporalTilingConfig,
            TilingConfig,
        )

        lat = latent.to(self.device, self.dtype)
        cfg = TilingConfig(
            temporal_config=TemporalTilingConfig(
                tile_size_in_frames=_TILE_FRAMES, tile_overlap_in_frames=_TILE_OVERLAP,
            )
        )
        chunks = [c.cpu() for c in self.decoder.tiled_decode(lat, tiling_config=cfg)]
        return torch.cat(chunks, dim=2).float()
