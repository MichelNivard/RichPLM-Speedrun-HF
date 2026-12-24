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


class Fused(Packed):
    def setup(self, fp8):
        import transformer_engine.pytorch as te
        from transformer_engine.common import recipe

        self.fp8 = fp8
        self.ctx = partial(
            te.fp8_autocast,
            enabled=fp8,
            fp8_recipe=recipe.DelayedScaling(fp8_format=recipe.Format.HYBRID),
        )
        # Deliberately keep TE wrappers outside the state dict. The forward
        # and validation paths see the very same trainable nn.Parameters.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            self.wrappers = [projections(layer, te) for layer in self.encoder.layers]
        self.checked = False

    def encode(self, ids, valid):
        if not self.training:
            return ProteinTransformer.encode(self, ids, valid)
        indices, cu = self.layout
        pos = indices % ids.shape[1]
        h = self.token_emb(ids.flatten().index_select(0, indices)) + self.pos_emb(pos)
        # One isolated dummy segment for aligned GEMMs. Exclude it from every head.
        pad = (-len(indices)) % 16
        if pad:
            h = F.pad(h, (0, 0, 0, pad))
            cu = torch.cat((cu, cu[-1:] + pad))
        h = h.bfloat16()
        with self.ctx():
            for qkv, out, mlp in self.wrappers:
                q, k, v = qkv(h).view(-1, 3, self.preset.heads, 64).unbind(1)
                hidden = Flash.apply(q, k, v, cu, 0.0)
                h = h + out(hidden.flatten(1))
                h = h + mlp(h)
        if not self.checked:
            count = sum(bool(m.fp8) for block in self.wrappers for m in block)
            print("FP8 active modules", count, flush=True)
            if count != (3 * len(self.wrappers) if self.fp8 else 0):
                raise ValueError("Unexpected projection precision")
            self.checked = True
        h = self.norm(h[: len(indices)].float())
        result = h.new_zeros((ids.numel(), h.shape[1]))
        return result.index_copy_(0, indices, h).view(*ids.shape, h.shape[1])
