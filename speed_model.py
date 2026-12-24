"""Variable-length, bidirectional attention for RichPLM on Hopper."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from model import ProteinTransformer
from protocol import FOLDCOMP_WIDTHS


class Flash(torch.autograd.Function):
    """Use the FlashAttention kernels bundled with the pinned PyTorch image."""

    @staticmethod
    def forward(ctx, q, k, v, cu, dropout):
        out, lse, seed, offset, _ = torch.ops.aten._flash_attention_forward.default(
            q, k, v, cu, cu, 512, 512, dropout, False, False
        )
        ctx.save_for_backward(q, k, v, out, lse, cu, seed, offset)
        ctx.dropout = dropout
        return out

    @staticmethod
    def backward(ctx, grad):
        q, k, v, out, lse, cu, seed, offset = ctx.saved_tensors
        dq, dk, dv = torch.ops.aten._flash_attention_backward.default(
            grad.contiguous(),
            q,
            k,
            v,
            out,
            lse,
            cu,
            cu,
            512,
            512,
            ctx.dropout,
            False,
            seed,
            offset,
        )
        return dq, dk, dv, None, None


def packed_block(layer, x, cu):
    attn = layer.self_attn
    qkv = F.linear(layer.norm1(x), attn.in_proj_weight, attn.in_proj_bias)
    q, k, v = qkv.view(-1, 3, attn.num_heads, attn.head_dim).unbind(1)
    h = Flash.apply(q, k, v, cu, attn.dropout)
    x = x + layer.dropout1(attn.out_proj(h.flatten(1)))
    h = layer.dropout(layer.activation(layer.linear1(layer.norm2(x))))
    return x + layer.dropout2(layer.linear2(h))


class Packed(ProteinTransformer):
    """Retain the original layers, state dict, validation and inference paths."""

    dense_pairs = True

    def setup(self, dropout, compile_block=True):
        for layer in self.encoder.layers:
            layer.self_attn.dropout = dropout
            layer.dropout.p = layer.dropout1.p = layer.dropout2.p = dropout
        self.block = (
            torch.compile(packed_block, dynamic=True) if compile_block else packed_block
        )

    def encode(self, ids, valid):
        if not self.training:
            return super().encode(ids, valid)
        indices, cu = self.layout
        pos = indices % ids.shape[1]
        h = self.token_emb(ids.flatten().index_select(0, indices)) + self.pos_emb(pos)
        if self.engram is not None:
            h = h + self.engram(ids, valid, indices)
        for layer in self.encoder.layers:
            h = self.block(layer, h, cu)
        h = self.norm(h)
        # Scatter back only once. All padded positions are masked in the eight losses.
        output = h.new_zeros((ids.numel(), h.shape[1]))
        return output.index_copy_(0, indices, h).view(*ids.shape, h.shape[1])


def map_tensors(x, func):
    if isinstance(x, torch.Tensor):
        return func(x)
    if isinstance(x, dict):
        return {k: map_tensors(v, func) for k, v in x.items()}
    if isinstance(x, tuple):
        return tuple(map_tensors(v, func) for v in x)
    return x


def prepare(data, rows, pin=True):
    batch = data.get(
        rows, True, True, "cpu", want_cs219=True, want_foldcomp=tuple(FOLDCOMP_WIDTHS)
    )
    flat = np.flatnonzero(batch[1].numpy())
    cu = np.empty(len(rows) + 1, dtype=np.int32)
    cu[0] = 0
    np.cumsum(data.length[rows], out=cu[1:])
    if cu[-1] != len(flat):
        raise ValueError("Invalid attention offsets")
    item = (batch, (torch.from_numpy(flat), torch.from_numpy(cu)))
    return map_tensors(item, lambda x: x.pin_memory()) if pin else item


def prefetch(data, batches, device, depth=3):
    """One ordered CPU producer. Bound outstanding allocations and GPU work."""
    queue = deque()
    outstanding = deque()
    with ThreadPoolExecutor(1) as pool:

        def consume():
            rows, future = queue.popleft()
            if len(outstanding) >= depth:
                outstanding.popleft().synchronize()
            batch, layout = map_tensors(
                future.result(), lambda x: x.to(device, non_blocking=True)
            )
            return rows, batch, layout

        for rows in batches:
            queue.append((rows, pool.submit(prepare, data, rows)))
            if len(queue) >= depth:
                yield consume()
                outstanding.append(torch.cuda.current_stream().record_event())
        while queue:
            yield consume()
