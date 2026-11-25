"""Serializable components using the released model's original computation."""
from types import SimpleNamespace

import torch
from diffusers import ConfigMixin, ModelMixin, SchedulerMixin
from diffusers.configuration_utils import register_to_config

from omni_reason._vendor.reason.model.model import VideoDiT
from omni_reason._vendor.reason.model.diffusion import FlowMatchScheduler
from omni_reason._vendor.reason.model.vae.video_vae import VideoVAE
from omni_reason._vendor.reason.model.text_connector import TextConnector
from omni_reason._vendor.reason.model.text_refine import TextRefiner
from omni_reason._vendor.ltx.model.video_vae import VideoEncoderConfigurator, VideoDecoderConfigurator
from omni_reason._vendor.ltx.text_encoders.gemma.encoders.encoder_configurator import EmbeddingsProcessorConfigurator


class OmniReasonTransformer(VideoDiT, ModelMixin, ConfigMixin):
    """The checkpoint's VideoDiT, with Diffusers save/load support."""

    @register_to_config
    def __init__(self, dim=4096, layers=48, heads=32, head_dim=128,
                 in_channels=128, out_channels=128, ffn_mult=4, eps=1e-6,
                 backend="sdpa", caption_dim=4096, text_padding="tiled_registers",
                 ada_layout="split"):
        VideoDiT.__init__(self, dim, layers, heads, head_dim, in_channels,
                          out_channels, ffn_mult, eps, backend, caption_dim,
                          text_padding, ada_layout)


class OmniReasonVAE(ModelMixin, ConfigMixin):
    """Original video encoder/decoder and the original temporal decode tiling."""

    @register_to_config
    def __init__(self, architecture):
        super().__init__()
        self.encoder = VideoEncoderConfigurator.from_config({"vae": architecture})
        self.decoder = VideoDecoderConfigurator.from_config({"vae": architecture})

    encode = VideoVAE.encode
    decode = VideoVAE.decode


class OmniReasonConnectors(ModelMixin, ConfigMixin):
    """Frozen video text preprocessing. CPU placement preserves the baseline."""

    @register_to_config
    def __init__(self, architecture):
        super().__init__()
        # Construct on meta before discarding the unused audio branch.
        with torch.device("meta"):
            processor = EmbeddingsProcessorConfigurator.from_config({"transformer": architecture})
        processor.audio_connector = None
        processor.feature_extractor.audio_aggregate_embed = None
        self.processor = processor

    def extract(self, hidden_states, attention_mask, padding_side="left"):
        adapter = SimpleNamespace(processor=self.processor, device=self.device, dtype=self.dtype)
        adapter._inputs = lambda hs, mask: TextConnector._inputs(adapter, hs, mask)
        return TextConnector.extract(adapter, hidden_states, attention_mask, padding_side)

    def refine(self, context, context_mask):
        adapter = SimpleNamespace(_connector=self.processor.video_connector, dtype=self.dtype)
        return TextRefiner.__call__(adapter, context, context_mask)


class OmniReasonScheduler(FlowMatchScheduler, SchedulerMixin, ConfigMixin):
    """Original flow schedule; CFG and fp32 Euler state remain in the sampler."""

    @register_to_config
    def __init__(self, base_shift=0.95, max_shift=2.05, terminal=0.1, stretch=True):
        FlowMatchScheduler.__init__(self, base_shift, max_shift, terminal, stretch)
