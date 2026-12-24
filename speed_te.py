"""Transformer Engine training with packed tokens and native RichPLM parameters."""

from functools import partial

import torch
import torch.nn.functional as F

from model import ProteinTransformer
from speed_model import Flash, Packed


def bind_norm(module, norm):
    module.layer_norm_weight = norm.weight
    module.layer_norm_bias = norm.bias


def projections(layer, te):
    """Alias the native master parameters, including every bias and layer norm."""
    attn = layer.self_attn
    dim = attn.embed_dim
    opts = dict(device=attn.in_proj_weight.device, params_dtype=torch.float32)
    qkv = te.LayerNormLinear(dim, dim * 3, eps=layer.norm1.eps, **opts)
    out = te.Linear(dim, dim, **opts)
    mlp = te.LayerNormMLP(
        dim, layer.linear1.out_features, eps=layer.norm2.eps, activation="gelu", **opts
    )
    bind_norm(qkv, layer.norm1)
    bind_norm(mlp, layer.norm2)
    qkv.weight, qkv.bias = attn.in_proj_weight, attn.in_proj_bias
    out.weight, out.bias = attn.out_proj.weight, attn.out_proj.bias
    mlp.fc1_weight, mlp.fc1_bias = layer.linear1.weight, layer.linear1.bias
    mlp.fc2_weight, mlp.fc2_bias = layer.linear2.weight, layer.linear2.bias
    blocks = (qkv, out, mlp)
    if {id(p) for m in blocks for p in m.parameters()} != {
        id(p) for p in layer.parameters()
    }:
        raise RuntimeError("TE parameter layout changed")
    return blocks


def precision_ranges(mode, progress, layers):
    """Intervals of zero-based layers. Only the middle interval can use FP8."""
    if mode == "fp8":
        return [(0, layers, True)]
    if mode == "mixed" and 0.03 <= progress < 0.80:
        return [(0, 2, False), (2, layers - 2, True), (layers - 2, layers, False)]
    return [(0, layers, False)]


class Fused(Packed):
    def setup(self, mode):
        import transformer_engine.pytorch as te
        from transformer_engine.common import recipe

        self.mode = mode
        self.progress = 0.0
        self.ctx = partial(
            te.fp8_autocast,
            fp8_recipe=recipe.DelayedScaling(fp8_format=recipe.Format.HYBRID),
        )
        # Deliberately keep TE wrappers outside the state dict. The forward
        # and validation paths see the very same trainable nn.Parameters.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            self.wrappers = [projections(layer, te) for layer in self.encoder.layers]
        self.checked = None

    def encode(self, ids, valid):
        if not self.training:
            return ProteinTransformer.encode(self, ids, valid)
        indices, cu = self.layout
        pos = indices % ids.shape[1]
        h = self.token_emb(ids.flatten().index_select(0, indices)) + self.pos_emb(pos)
        if self.engram is not None:
            h = h + self.engram(ids, valid, indices)
        # One isolated dummy segment for aligned GEMMs. Exclude it from every head.
        pad = (-len(indices)) % 16
        if pad:
            h = F.pad(h, (0, 0, 0, pad))
            cu = torch.cat((cu, cu[-1:] + pad))
        h = h.bfloat16()
        diff = torch.zeros_like(h) if self.streams is not None else None
        if self.skip_gate is not None:
            saved = None
            gate = self.skip_gate(h[..., :12]).sigmoid().to(h.dtype)
        ranges = precision_ranges(self.mode, self.progress, len(self.wrappers))
        for lo, hi, enabled in ranges:
            with self.ctx(enabled=enabled):
                for i, (qkv, out, mlp) in enumerate(self.wrappers[lo:hi], lo):
                    if self.skip_gate is not None and i == 7:
                        h = torch.addcmul(h, gate, saved)
                    read = h
                    if self.streams is not None:
                        read, gates = self.streams.read(i, h, diff)
                    q, k, v = qkv(read).view(-1, 3, self.preset.heads, 64).unbind(1)
                    hidden = Flash.apply(q, k, v, cu, 0.0)
                    attention = out(hidden.flatten(1))
                    x = read + attention
                    if self.streams is None:
                        h = x + mlp(x)
                    else:
                        h, diff = self.streams.write(h, diff, gates, attention, mlp(x))
                    if self.skip_gate is not None and i == 3:
                        saved = h
        if self.checked != ranges:
            active = [bool(m.fp8) for block in self.wrappers for m in block]
            expected = [
                enabled for lo, hi, enabled in ranges for _ in range(3 * (hi - lo))
            ]
            print(
                "FP8 active modules", sum(active), "progress", self.progress, flush=True
            )
            if active != expected:
                raise ValueError("Unexpected projection precision")
            self.checked = ranges
        h = self.norm(h[: len(indices)].float())
        result = h.new_zeros((ids.numel(), h.shape[1]))
        return result.index_copy_(0, indices, h).view(*ids.shape, h.shape[1])
