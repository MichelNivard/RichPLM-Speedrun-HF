"""A single, fixed eight-loss benchmark with exact exposure and a fixed mask panel."""

import json
import math
import os
import time
from pathlib import Path

import torch

from batches import Corpus
from fetch import sha256
from model import Preset, ProteinTransformer
from objectives import step_loss
from protocol import FOLDCOMP_WIDTHS, LOSS_VERSION
from speed_data import MASK, PACK, TOKENS
from speed_model import Packed, prefetch
from train import atomic_save
from validation import PERCENT, ValidationCurve

REFERENCE_NLL = 2.4991136020297073
BATCH = 98304
MUON = {
    "muon": 0.006,
    "muon12": 0.012,
    "muon-nodrop": 0.006,
    "muon-fp8": 0.006,
    "muon12-fp8": 0.012,
    "muon-fused": 0.006,
    "muon-mixed": 0.006,
    "normuon-mixed": 0.006,
    "muon18-mixed": 0.018,
    "groups-mixed": 0.012,
    "engram-groups-mixed": 0.012,
    "engram-mixed": 0.012,
    "streams-mixed": 0.012,
    "muon12-mixed": 0.012,
}
RECIPES = ("reference", "packed", "nodrop", "fp8", "fused", "mixed", *MUON)


def schedule(progress):
    if progress < 0.03:
        return progress / 0.03
    return 0.1 + 0.45 * (1 + math.cos(math.pi * (progress - 0.03) / 0.97))


class TailAverage:
    """Uniform mean of late FP32 weights, scored separately from the trained model."""

    def __init__(self):
        self.count = 0
        self.mean = []

    @torch.no_grad()
    def observe(self, model):
        params = list(model.parameters())
        self.count += 1
        if not self.mean:
            self.mean = [p.detach().clone() for p in params]
        else:
            torch._foreach_lerp_(self.mean, params, 1 / self.count)

    @torch.no_grad()
    def apply(self, model):
        if not self.count:
            raise ValueError("Empty weight average")
        for p, m in zip(model.parameters(), self.mean, strict=True):
            p.copy_(m)


def main(pack, folder, recipe, rows):
    if rows not in (1_000_000, 5_000_000) or recipe not in RECIPES:
        raise ValueError("Unknown speedrun")
    if sha256(pack / "manifest.json") != PACK:
        raise ValueError("Wrong benchmark pack")
    device = torch.device("cuda")
    start = time.monotonic()
    torch.manual_seed(7)
    torch.set_float32_matmul_precision("high")
    data = Corpus(pack, "train", pack / "geometry")
    if (
        len(data.length) != rows
        or (rows == 5_000_000 and data.off[-1] != TOKENS)
        or data.loss_version != LOSS_VERSION
    ):
        raise ValueError("Wrong corpus")
    # Prefix of the original training split, never a new validation split.
    target = int(data.off[rows])
    fast = recipe != "reference"
    preset = Preset()
    model_type = Packed if fast else ProteinTransformer
    fused = recipe.endswith(("fp8", "fused", "mixed"))
    if fused:
        from speed_te import Fused

        model_type = Fused
    model = model_type(
        preset,
        engram="engram" in recipe,
        two_streams="streams" in recipe,
        foldcomp_heads=tuple(FOLDCOMP_WIDTHS),
        bond_mean=data.foldcomp_info["bond_mean"],
        bond_std=data.foldcomp_info["bond_std"],
    ).to(device)
    if fused:
        model.setup(recipe.split("-")[-1])
    elif fast:
        model.setup(0.0 if recipe.endswith("nodrop") else 0.1)
    else:
        model.compile_encoder("blocks")
    if recipe in MUON:
        from speed_muon import Hybrid

        opt = Hybrid(
            model,
            MUON[recipe],
            normalize=recipe.startswith("normuon"),
            grouped="groups" in recipe,
        )
    else:
        opt = torch.optim.AdamW(
            model.parameters(), lr=0.0003, weight_decay=0.01, fused=True
        )
    sig = dict(
        arm="joint",
        losses=8,
        mlm_weight=0.2,
        loss_version=LOSS_VERSION,
        foldcomp_heads=list(FOLDCOMP_WIDTHS),
        distance_mode="full",
        seed=7,
        batch=BATCH,
        tokens=target,
        proteins=rows,
        preset=preset.to_dict(),
        pack=PACK,
        geo=sha256(pack / "geometry/manifest.json"),
        recipe=recipe,
        compile=not fused,
        engram="engram" in recipe,
        two_streams="streams" in recipe,
        parameters=sum(p.numel() for p in model.parameters()),
    )
    if recipe in MUON:
        sig["muon_peak"] = MUON[recipe]
    folder.mkdir(parents=True, exist_ok=False)
    curve = ValidationCurve(Corpus(pack, "valid"), device, folder, sig, 0)
    if curve.panel.mask_hash != MASK or curve.panel.counts.sum() != 214270:
        raise ValueError("Validation panel mismatch")
    marks = list(PERCENT[1:] if rows == 5_000_000 else (10, 25, 50, 75, 100))

    def model_state():
        return dict(
            model_state_dict=model.state_dict(),
            architecture=preset.to_dict(),
            step=step,
            position=(step, tokens, 0, step, proteins),
            signature=sig,
        )

    def validate():
        curve.record(model, step, tokens, proteins)
        point = curve.points[-1]
        point["elapsed_s"] = round(time.monotonic() - start, 3)
        if (
            rows == 5_000_000
            and point["masked_nll"] <= REFERENCE_NLL
            and not (folder / "target.pt").exists()
        ):
            point["target_reached"] = True
            atomic_save(model_state(), folder / "target.pt")
            print("TARGET", step, tokens, point["elapsed_s"], flush=True)
        curve.write()
        print(
            "VALID",
            recipe,
            {k: v for k, v in point.items() if k != "nll_by_protein"},
            flush=True,
        )

    step = tokens = proteins = previous = 0
    validate()
    batches = data.batches(7, 0, BATCH)
    if fast:
        stream = prefetch(data, batches, device)
    else:
        stream = (
            (
                r,
                data.get(
                    r,
                    True,
                    True,
                    device,
                    want_cs219=True,
                    want_foldcomp=tuple(FOLDCOMP_WIDTHS),
                ),
                None,
            )
            for r in batches
        )
    tail = TailAverage() if "groups" in recipe or recipe == "muon18-mixed" else None
    final_step = 3295 if rows == 1_000_000 else 16478
    mark = time.monotonic()
    for r, batch, layout in stream:
        if fast:
            model.layout = layout
        n = int(data.length[r].sum())
        if fused:
            model.progress = tokens / target
        ratio = schedule((tokens + n) / target)
        for group in opt.param_groups:
            group["lr"] = group.get("lr_scale", 1) * 0.0003 * ratio
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, parts = step_loss(model, batch, "joint", 7, step, 256, mlm_weight=0.2)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=not fast
        )
        if fast:
            torch._assert_async(
                torch.isfinite(norm) & torch.isfinite(loss), "nonfinite loss/gradient"
            )
        opt.step()
        step += 1
        if (
            tail is not None
            and 0 <= final_step - step < 250
            and (final_step - step) % 4 == 0
        ):
            tail.observe(model)
        proteins += len(r)
        tokens += n
        if marks and tokens * 100 >= target * marks[0]:
            marks.pop(0)
            validate()
        if step == 1 or step % 50 == 0 or tokens == target:
            torch.cuda.synchronize()
            now = time.monotonic()
            record = dict(
                step=step,
                tokens=tokens,
                proteins=proteins,
                elapsed_s=now - start,
                tokens_s=(tokens - previous) / (now - mark),
                lr=opt.param_groups[0]["lr"],
                peak_GB=torch.cuda.max_memory_allocated() / 1e9,
                reserved_GB=torch.cuda.max_memory_reserved() / 1e9,
                **{k: float(v) for k, v in parts.items()},
            )
            line = json.dumps(record, allow_nan=False)
            print(line, flush=True)
            with (folder / "steps.jsonl").open("a") as f:
                print(line, file=f)
            mark, previous = now, tokens
        if step % 1000 == 0 or tokens == target:
            state = model_state()
            atomic_save(
                dict(
                    **state,
                    optimizer=opt.state_dict(),
                    rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(),
                ),
                folder / "latest.pt",
            )
    if marks or tokens != target or proteins != rows or step != final_step:
        raise ValueError("Incomplete benchmark")
    atomic_save(state, folder / "final.pt")
    summary = dict(
        signature=sig,
        step=step,
        mask_hash=MASK,
        nll=curve.points[-1]["masked_nll"],
        elapsed_s=time.monotonic() - start,
        peak_GB=record["peak_GB"],
        reserved_GB=record["reserved_GB"],
        gpu=torch.cuda.get_device_name(),
    )
    if tail is not None:
        # Keep latest, target, final and the comparison curve untouched.
        tail.apply(model)
        panel = curve.panel
        score = float(panel.score(model).sum() / panel.counts.sum())
        summary.update(
            tail_nll=score,
            tail_count=tail.count,
            tail_elapsed_s=time.monotonic() - start,
        )
        print("TAIL", tail.count, score, flush=True)
        if score < summary["nll"]:
            atomic_save(
                dict(**model_state(), tail_count=tail.count), folder / "tail.pt"
            )
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print("FINAL", summary, flush=True)


if __name__ == "__main__":
    main(
        Path("/work/pack"),
        Path("/work/runs") / os.environ["RECIPE"],
        os.environ["RECIPE"],
        int(os.environ["TRAIN_ROWS"]),
    )
