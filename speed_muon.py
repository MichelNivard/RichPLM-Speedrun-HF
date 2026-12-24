"""Single-GPU batched Muon for encoder matrices. AdamW on all other parameters.

Based on the Muon algorithm by Keller Jordan et al. (github.com/KellerJordan/Muon).
"""

import math

import torch

# Polar Express, Amsel et al. (arXiv 2505.16932). Five stages as in
# modded-nanogpt record 80, 2026-04-08_PairedHeadMuon.
POLAR_EXPRESS = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]


def polar(x, steps=5, express=False):
    """Fifth-degree Newton-Schulz steps, normalizing each matrix separately."""
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.mT
    x = x.to(torch.bfloat16)
    norm = x.norm(dim=(-2, -1), keepdim=True)
    if express:
        if steps != 5:
            raise ValueError("Polar Express uses five stages")
        x = x / (norm * 1.02 + 1e-6)
        coefficients = POLAR_EXPRESS
    else:
        x = x / (norm + 1e-7)
        coefficients = [(3.4445, -4.775, 2.0315)] * steps
    for a, b, c in coefficients:
        g = x @ x.mT
        p = torch.baddbmm(g, g, g, beta=b, alpha=c)
        x = torch.baddbmm(x, p, x, beta=a)
    return x.mT if transposed else x


def normalize_update(update, variance):
    """NorMuon (arXiv 2510.05491). Preserve the per-matrix Frobenius norm."""
    axis = -1 if update.shape[-2] >= update.shape[-1] else -2
    energy = update.float().square().mean(dim=axis, keepdim=True)
    variance.lerp_(energy, 0.05)
    inv = variance.clamp_min(1e-10).rsqrt()
    axes = (-2, -1)
    original = energy.sum(dim=axes, keepdim=True)
    scaled = (energy * inv.square()).sum(dim=axes, keepdim=True)
    factor = inv * (original / scaled.clamp_min(1e-10)).sqrt()
    return update * factor.to(update.dtype)


def paired_qk(x, head_dim):
    """Split Q and K into adjacent head pairs while keeping each V intact."""
    width = x.shape[-1]
    if width % (head_dim * 2):
        raise ValueError("Need an even number of heads")
    x = x.reshape(-1, 3, width, width)
    qk = x[:, :2].reshape(-1, head_dim * 2, width)
    pairs = polar(qk, express=True).view(-1, 2, width, width)
    values = polar(x[:, 2], express=True)
    return torch.cat((pairs, values.unsqueeze(1)), dim=1).view(-1, width, width)


class Hybrid:
    """Stack like-shaped layers for each polar iteration. Split fused Q/K/V."""

    def __init__(
        self,
        model,
        peak,
        steps=5,
        normalize=False,
        grouped=False,
        express=False,
        paired=False,
    ):
        self.peak = peak
        self.express = express
        self.paired = paired
        self.head_dim = model.preset.width // model.preset.heads
        if paired and (not express or steps != 5):
            raise ValueError("Use paired Q/K with five-stage Polar Express")
        self.steps = steps
        self.groups = []
        self.buffers = []
        for key in (
            "self_attn.in_proj_weight",
            "self_attn.out_proj.weight",
            "linear1.weight",
            "linear2.weight",
        ):
            params = [layer.get_parameter(key) for layer in model.encoder.layers]
            self.groups.append(params)
            self.buffers.append(
                torch.zeros(
                    (len(params), *params[0].shape),
                    device=params[0].device,
                    dtype=torch.bfloat16,
                )
            )
        matrices = {id(p) for group in self.groups for p in group}
        adam_groups = {1: [], 3: [], 10: []}
        for name, p in model.named_parameters():
            if id(p) in matrices:
                continue
            scale = 1
            if grouped:
                if name.startswith(
                    ("token_emb.", "pos_emb.", "engram.near.", "engram.wide.")
                ):
                    scale = 10
                elif not name.startswith(("encoder.", "norm.", "engram.")):
                    scale = 3
            adam_groups[scale].append(p)
        self.adam = torch.optim.AdamW(
            [
                dict(params=params, lr_scale=scale, lr=scale * 0.0003)
                for scale, params in adam_groups.items()
                if params
            ],
            lr=0.0003,
            weight_decay=0.01,
            fused=next(model.parameters()).is_cuda,
        )
        self.param_groups = self.adam.param_groups
        self.iteration = 0
        self.variance = []
        if normalize:
            for i, buf in enumerate(self.buffers):
                b, r, c = buf.shape
                if i == 0:
                    b, r = b * 3, r // 3
                shape = (b, r, 1) if r >= c else (b, 1, c)
                self.variance.append(torch.zeros(shape, device=buf.device))

    def zero_grad(self, set_to_none=True):
        self.adam.zero_grad(set_to_none=set_to_none)
        for group in self.groups:
            for p in group:
                p.grad = None

    @torch.no_grad()
    def step(self):
        lr = self.peak * self.param_groups[0]["lr"] / 0.0003
        momentum = 0.85 + 0.10 * min(1.0, self.iteration / 300.0)
        self.adam.step()
        for i, (params, buf) in enumerate(zip(self.groups, self.buffers)):
            grad = torch.stack([p.grad for p in params]).to(buf.dtype)
            buf.lerp_(grad, 1 - momentum)
            update = grad.lerp_(buf, momentum)
            if i == 0:
                update = update.view(-1, update.size(-1), update.size(-1))
            height, width = update.shape[-2:]
            scale = math.sqrt(max(1.0, height / width))
            update = (
                paired_qk(update, self.head_dim)
                if i == 0 and self.paired
                else polar(update, self.steps, self.express)
            )
            if self.variance:
                update = normalize_update(update, self.variance[i])
            update = update.reshape_as(buf)
            torch._foreach_mul_(params, 1 - lr * 0.01)
            torch._foreach_add_(params, list(update.unbind()), alpha=-lr * scale)
        self.iteration += 1

    def state_dict(self):
        return dict(
            adam=self.adam.state_dict(),
            momentum=self.buffers,
            variance=self.variance,
            iteration=self.iteration,
            peak=self.peak,
            steps=self.steps,
            express=self.express,
            paired=self.paired,
        )

    def load_state_dict(self, state):
        if (state.get("express", False), state.get("paired", False)) != (
            self.express,
            self.paired,
        ):
            raise ValueError("Polar configuration changed")
        if (state["peak"], state["steps"]) != (self.peak, self.steps):
            raise ValueError("Muon configuration changed")
        self.adam.load_state_dict(state["adam"])
        for buf, value in zip(self.buffers, state["momentum"], strict=True):
            buf.copy_(value)
        for buf, value in zip(self.variance, state.get("variance", []), strict=True):
            buf.copy_(value)
        self.iteration = state["iteration"]
