"""A single, fixed eight-loss benchmark with exact exposure and a fixed mask panel."""

import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from batches import Corpus
from fetch import sha256
from model import Preset, ProteinTransformer
from objectives import step_loss
from protocol import FOLDCOMP_WIDTHS, LOSS_VERSION
from speed_data import (
    EXTRA_GEO,
    EXTRA_PACK,
    EXTRA_TOKENS,
    MASK,
    PACK,
    TOKENS,
    second_pack,
)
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
    "skip-engram-groups-mixed": 0.012,
    "polar-engram-groups-mixed": 0.012,
    "paired-engram-groups-mixed": 0.012,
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


def two_packs(data, pack, device):
    # The second corpus is verified in full before its first training batch.
    original = json.loads((pack / "manifest.json").read_bytes())
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(second_pack, pack.parent / "extra", original)
        for part in range(2):
            if part:
                root = future.result()
                data = Corpus(root, "train", root / "geometry")
                if (
                    len(data.length) != 10_000_000
                    or data.off[-1] != EXTRA_TOKENS
                    or data.loss_version != LOSS_VERSION
                ):
                    raise ValueError("Wrong extension")
            for r, batch, layout in prefetch(data, data.batches(7, 0, BATCH), device):
                yield r, batch, layout, int(data.length[r].sum())


def main(pack, folder, recipe, rows):
    long_run = rows == 15_000_000
    if long_run and (
        recipe != "engram-groups-mixed" or os.environ.get("STOP_AT_TARGET") == "1"
    ):
        raise ValueError("Only full grouped Muon plus engram at 15M")
    if rows not in (1_000_000, 5_000_000, 15_000_000) or recipe not in RECIPES:
        raise ValueError("Unknown speedrun")
    if sha256(pack / "manifest.json") != PACK:
        raise ValueError("Wrong benchmark pack")
    stop_on_hit = os.environ.get("STOP_AT_TARGET", "0") == "1"
    device = torch.device("cuda")
    start = time.monotonic()
    torch.manual_seed(7)
    torch.set_float32_matmul_precision("high")
    data = Corpus(pack, "train", pack / "geometry")
    if (
        len(data.length) != min(rows, 5_000_000)
        or (rows >= 5_000_000 and data.off[-1] != TOKENS)
        or data.loss_version != LOSS_VERSION
    ):
        raise ValueError("Wrong corpus")
    # Prefix of the original training split, never a new validation split.
    target = int(data.off[-1]) + (EXTRA_TOKENS if long_run else 0)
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
        gated_skip=recipe.startswith("skip-"),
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
            express=recipe.startswith(("polar-", "paired-")),
            paired=recipe.startswith("paired-"),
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
        gated_skip=recipe.startswith("skip-"),
        stop_at_target=stop_on_hit,
        parameters=sum(p.numel() for p in model.parameters()),
    )
    if long_run:
        sig.update(extra_pack=EXTRA_PACK, extra_geo=EXTRA_GEO, fresh=True)
    if recipe in MUON:
        sig["muon_peak"] = MUON[recipe]
    folder.mkdir(parents=True, exist_ok=False)
    curve = ValidationCurve(Corpus(pack, "valid"), device, folder, sig, 0)
    if curve.panel.mask_hash != MASK or curve.panel.counts.sum() != 214270:
        raise ValueError("Validation panel mismatch")
    marks = list(PERCENT[1:] if rows >= 5_000_000 else (10, 25, 50, 75, 100))

    if stop_on_hit and rows == 1_000_000:
        marks = [10, 25, 50, 75, 80, 85, 90, 95, 100]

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
            (rows == 5_000_000 or stop_on_hit)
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
    stopped = False
    batches = data.batches(7, 0, BATCH)
    if long_run:
        stream = two_packs(data, pack, device)
    elif fast:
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
    if not long_run:
        stream = (
            (r, batch, layout, int(data.length[r].sum())) for r, batch, layout in stream
        )
    tail = TailAverage() if "groups" in recipe or recipe == "muon18-mixed" else None
    final_step = {1_000_000: 3295, 5_000_000: 16478, 15_000_000: 48522}[rows]
    mark = time.monotonic()
    for r, batch, layout, n in stream:
        if fast:
            model.layout = layout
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
        if long_run and step == 16478:
            if proteins != 5_000_000 or tokens != TOKENS:
                raise ValueError("5M boundary mismatch")
            validate()
            atomic_save(model_state(), folder / "at_5m.pt")
            print("FIVE_MILLION", step, tokens, flush=True)
        if marks and tokens * 100 >= target * marks[0]:
            marks.pop(0)
            validate()
            stopped = stop_on_hit and curve.points[-1].get("target_reached", False)
        if step == 1 or step % 50 == 0 or tokens == target or stopped:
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
        if step % 1000 == 0 or tokens == target or stopped:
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
        if stopped:
            break
    if not stopped and (
        marks or tokens != target or proteins != rows or step != final_step
    ):
        raise ValueError("Incomplete benchmark")
    atomic_save(state, folder / "final.pt")
    summary = dict(
        signature=sig,
        step=step,
        seen=proteins,
        residues=tokens,
        stopped_at_target=stopped,
        mask_hash=MASK,
        nll=curve.points[-1]["masked_nll"],
        elapsed_s=time.monotonic() - start,
        peak_GB=record["peak_GB"],
        reserved_GB=record["reserved_GB"],
        gpu=torch.cuda.get_device_name(),
    )
    if tail is not None and step == final_step:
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
