"""Static-prefix reuse for the unconditioned CFG pass on Trainium (``--optimization fast``).

Port of ``omni_reason.optimization.StaticPrefixRequest`` onto the Neuron TP ``RequestCompute``
(compact timesteps, per-rank RoPE head slice). Condition rows never attend target keys and
have timestep 0, so with the text channel closed (context=None) their per-layer K/V do not
change across denoising steps. Step 0 runs the unconditioned pass at full length and records
each block's prefix K/V; later unconditioned passes run only the target rows against the cached
prefix K/V and their own K/V. The conditioned pass is unchanged.

Under TP every module the block calls is already TP-local (column-parallel q/k/v/gate,
row-parallel to_out/ff.2 with all-reduce, TPRMSNorm), so the cached K/V are this rank's head
shard and no extra collective is needed.

Cached-pass attention: when every target row attends every key (true for the packer's masks;
checked), attention is computed as two unmasked parts -- against the cached prefix K/V and
against the target K/V -- merged with a log-sum-exp (softmax statistics in fp32). On trn2 this
was faster than concatenating K/V per block (one block x48 at 1,008 tokens: 56.1 ms two-part,
178.6 ms with the concatenation, 95.9 ms for the full pass). Otherwise it falls back to the
sliced mask and a K/V concatenation. Different matrix shapes change rounding, so the output is
not bit-identical to ``reuse``.
"""
import torch
import torch.nn.functional as F
from omni_reason.neuron.compute import RequestCompute
from omni_reason._vendor.reason.model.transformer.transformer import rms, _apply_head_gate
from omni_reason._vendor.reason.model.transformer.rope import apply_rope


class PrefixBlock(torch.nn.Module):
    """Self-attention + FFN of one VideoBlock (the uncond pass skips cross-attention)."""

    def __init__(self, block, prefix):
        super().__init__()
        self.block = block
        self.prefix = prefix

    def capture(self, x, ada, pe, mask):
        out, k, v = self._run(x, ada, pe, mask, None, None)
        return out, k[:, :, :self.prefix].contiguous(), v[:, :, :self.prefix].contiguous()

    def cached(self, x, ada, pe, mask, static_k, static_v):
        if mask is not None:
            return self._run(x, ada, pe, mask, static_k, static_v)[0]
        return self._two_part(x, ada, pe, static_k, static_v)

    def _two_part(self, x, ada, pe, sk, sv):
        block = self.block
        attn = block.attn
        shift, scale, gate = block._ada(ada, slice(0, 3))
        z = rms(x, block.eps) * (1 + scale) + shift
        q = attn.q_norm(attn.to_q(z))
        k = attn.k_norm(attn.to_k(z))
        v = attn.to_v(z)
        q, k = apply_rope(q, *pe, attn.heads), apply_rope(k, *pe, attn.heads)
        b, t, _ = q.shape
        q, k, v = (u.view(b, t, attn.heads, -1).transpose(1, 2) for u in (q, k, v))
        sc = q.shape[-1] ** -0.5
        s1 = (q @ sk.transpose(-1, -2)).float() * sc
        s2 = (q @ k.transpose(-1, -2)).float() * sc
        m = torch.maximum(s1.amax(-1, keepdim=True), s2.amax(-1, keepdim=True))
        e1, e2 = torch.exp(s1 - m), torch.exp(s2 - m)
        den = e1.sum(-1, keepdim=True) + e2.sum(-1, keepdim=True)
        o = ((e1.to(v.dtype) @ sv).float() + (e2.to(v.dtype) @ v).float()) / den
        o = o.to(x.dtype).transpose(1, 2).reshape(b, t, -1)
        o = _apply_head_gate(o, z, attn.to_gate_logits, attn.heads)
        x = x + gate * attn.to_out(o)
        shift, scale, gate = block._ada(ada, slice(3, 6))
        x = x + gate * block.ff(rms(x, block.eps) * (1 + scale) + shift)
        return x

    def _run(self, x, ada, pe, mask, static_k, static_v):
        block = self.block
        attn = block.attn
        shift, scale, gate = block._ada(ada, slice(0, 3))
        z = rms(x, block.eps) * (1 + scale) + shift
        q = attn.q_norm(attn.to_q(z))
        k = attn.k_norm(attn.to_k(z))
        v = attn.to_v(z)
        q, k = apply_rope(q, *pe, attn.heads), apply_rope(k, *pe, attn.heads)
        b, t, _ = q.shape
        q, k, v = (u.view(b, t, attn.heads, -1).transpose(1, 2) for u in (q, k, v))
        if static_k is not None:
            k = torch.cat((static_k, k), 2)
            v = torch.cat((static_v, v), 2)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        o = o.transpose(1, 2).reshape(b, t, -1)
        o = _apply_head_gate(o, z, attn.to_gate_logits, attn.heads)
        x = x + gate * attn.to_out(o)
        shift, scale, gate = block._ada(ada, slice(3, 6))
        x = x + gate * block.ff(rms(x, block.eps) * (1 + scale) + shift)
        return x, k, v


class _Compiled(torch.nn.Module):
    """Separate compiled entry points so capture/cached each get their own NEFF."""

    def __init__(self, pb, method):
        super().__init__()
        self.pb = pb
        self.method = method

    def forward(self, *args):
        return getattr(self.pb, self.method)(*args)


class PrefixRequestCompute(RequestCompute):
    def __init__(self, model, batch, *, compile_backend='neuron', **kwargs):
        super().__init__(model, batch, **kwargs)
        dm = batch.denoise_mask.detach().cpu()
        if dm.shape[0] != 1 or not ((dm == 0) | (dm == 1)).all():
            raise ValueError('Prefix reuse needs one example with a binary denoise mask')
        target = dm[0].nonzero().flatten()
        self.prefix, self.length = int(target[0]), dm.shape[1]
        if self.prefix == 0 or not torch.equal(target, torch.arange(self.prefix, self.length)):
            raise ValueError('Expected a nonempty clean prefix and a contiguous final target')
        dense = batch.attention_mask
        if dense is None or dense.dtype != torch.bool:
            raise ValueError('Prefix reuse expects the packed boolean attention mask')
        if dense[:, :, :self.prefix, self.prefix:].any().item():
            raise ValueError('Condition rows attend target keys; prefix is not step-invariant')
        rows = dense[:, :, self.prefix:, :]
        # Target rows attending every key -> mask-free two-part attention; else sliced mask + cat.
        self.target_rows_mask = None if bool(rows.all().item()) else rows.contiguous()
        self.pe_target = tuple(p[:, :, self.prefix:].contiguous() for p in self.pe)
        # The compiled wrappers are kept on the model per prefix length, so a resident Engine
        # traces them once rather than on every request (dynamo guards on the module object).
        cache = model.__dict__.setdefault('_omni_prefix_blocks', {})
        key = (self.prefix, compile_backend)
        if key not in cache:
            blocks = [PrefixBlock(b, self.prefix).eval() for b in model.blocks]
            cap, hit = [], []
            for pb in blocks:
                c, h = _Compiled(pb, 'capture'), _Compiled(pb, 'cached')
                if compile_backend:
                    c.compile(backend=compile_backend, dynamic=False)
                    h.compile(backend=compile_backend, dynamic=False)
                cap.append(c)
                hit.append(h)
            cache[key] = (blocks, cap, hit)
        self.blocks, self.cap, self.hit = cache[key]
        self.prefix_kv = None
        self.uncond_full = self.uncond_cached = 0

    def __call__(self, tokens, timesteps, positions, mask=None, context=None,
                 context_mask=None, bounds=None, **structural):
        if context is not None:
            return super().__call__(tokens, timesteps, positions, mask, context,
                                    context_mask, bounds, **structural)
        if tokens is not self.last_tokens or timesteps is not self.last_timesteps:
            self.shared = self._prepare_step(tokens, timesteps)
            self.last_tokens, self.last_timesteps = tokens, timesteps
        x, ada, t_emb = self.shared
        p = self.prefix
        if self.prefix_kv is None:
            kv = []
            for c in self.cap:
                x, k, v = c(x, ada, self.pe, mask)
                kv.append((k, v))
            self.prefix_kv = kv
            self.uncond_full += 1
        else:
            # Materialize the target slices once per step: strided views as compiled-block
            # inputs are re-copied by every one of the 48 block graphs.
            x = x[:, p:].contiguous()
            t_emb = t_emb[:, p:]
            ada = (ada[:, :, p:] if ada.ndim == 4 else ada[:, p:]).contiguous()
            for h, (k, v) in zip(self.hit, self.prefix_kv):
                x = h(x, ada, self.pe_target, self.target_rows_mask, k, v)
            self.uncond_cached += 1
        shift, scale = (self.model.scale_shift_table[None, None] + t_emb[:, :, None]).unbind(2)
        result = self.model.proj_out(self.model.norm_out(x) * (1 + scale) + shift)
        if result.shape[1] != self.length:
            result = F.pad(result, (0, 0, p, 0))
        self.forward_calls += 1
        return result
