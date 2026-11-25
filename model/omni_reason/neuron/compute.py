"""Request-local fixed-weight inference computation for the native TP worker."""
import torch
from omni_reason._vendor.reason.model.model import _text_attn_bias
from omni_reason._vendor.reason.model.transformer.rope import rope_freqs


class RequestCompute:
    def __init__(self, model, batch, *, compact_time=False, cuda_graph_boundary=False):
        if model.training or getattr(model, '_sp_mesh', None) is not None:
            raise ValueError('Candidate supports eval inference without SP only')
        self.model = model
        self.compact_time = compact_time
        self.cuda_graph_boundary = cuda_graph_boundary
        dtype = model.patchify_proj.weight.dtype
        self.pe = rope_freqs(batch.positions, model.inner, model.heads, dtype=dtype)
        if getattr(model, '_tp_world', 1) > 1:
            from omni_reason.parallel.tp import slice_rope_for_tp
            self.pe = slice_rope_for_tp(self.pe, model._tp_rank, model._tp_world)
        self.structural = None
        if getattr(batch, 'roles', None) is not None:
            self.structural = model.structural(batch.roles, batch.role_position_ids,
                batch.alignments, batch.modality_ids).to(dtype)
        self.original_context = batch.context
        self.context, self.context_bias = batch.context, None
        context_mask = batch.context_mask
        if self.context is not None:
            if model.text_pad is not None:
                self.context, context_mask = model.text_pad(self.context, context_mask)
            if context_mask is not None:
                self.context_bias = _text_attn_bias(context_mask, dtype)
        self.target_mask = batch.denoise_mask.bool()
        if compact_time and not bool(((batch.denoise_mask == 0) | (batch.denoise_mask == 1)).all()):
            raise ValueError('Compact timesteps require binary source/target roles')
        self.last_tokens = self.last_timesteps = None
        self.shared = None
        self.forward_calls = self.step_preparations = 0

    def _prepare_step(self, tokens, timesteps):
        model = self.model
        x = model.patchify_proj(tokens)
        if self.structural is not None:
            x = x + self.structural
        if self.compact_time:
            # Independent optional candidate: only two timestep values occur.
            # Different GEMM shapes can alter rounding; full-model validation required.
            times = torch.stack((torch.zeros_like(timesteps[:, 0]), timesteps.amax(1)), 1)
            rows, embeddings = model.adaln(times)
            choose = self.target_mask.unsqueeze(-1)
            ada = torch.where(choose, rows[:, 1:2], rows[:, 0:1])
            t_emb = torch.where(choose, embeddings[:, 1:2], embeddings[:, 0:1])
        else:
            ada, t_emb = model.adaln(timesteps)
        if model.ada_layout == 'split':
            b, t, _ = ada.shape
            ada = ada.view(b, t, model.adaln.out.out_features // model.inner,
                           model.inner).permute(2, 0, 1, 3).contiguous()
        self.step_preparations += 1
        return x, ada, t_emb

    def __call__(self, tokens, timesteps, positions, mask=None, context=None,
                 context_mask=None, bounds=None, **structural):
        if self.cuda_graph_boundary:
            torch.compiler.cudagraph_mark_step_begin()
        if tokens is not self.last_tokens or timesteps is not self.last_timesteps:
            self.shared = self._prepare_step(tokens, timesteps)
            self.last_tokens, self.last_timesteps = tokens, timesteps
        x, ada, t_emb = self.shared
        ctx = ctx_bias = prompt_ada = None
        if context is not None:
            if context is not self.original_context:
                raise ValueError('Request context changed; construct a new request')
            ctx, ctx_bias = self.context, self.context_bias
            prompt_ada, _ = self.model.prompt_adaln(timesteps.amax(dim=1))
            prompt_ada = prompt_ada.view(prompt_ada.shape[0], 1, -1)
        for block in self.model.blocks:
            x = block(x, ada, self.pe, mask, ctx, ctx_bias, bounds, prompt_ada)
        shift, scale = (self.model.scale_shift_table[None, None] + t_emb[:, :, None]).unbind(2)
        x = self.model.norm_out(x) * (1 + scale) + shift
        result = self.model.proj_out(x)
        self.forward_calls += 1
        # Own output storage before a later graph iteration can recycle its pool.
        return result.clone() if self.cuda_graph_boundary else result
