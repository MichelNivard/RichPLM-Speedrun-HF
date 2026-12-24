"""Verify completed private runs and export aggregate timing and validation curves."""

import argparse
import csv
import json
import math
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from speed_data import EXTRA_GEO, EXTRA_PACK, EXTRA_TOKENS, TOKENS
from speedrun import TAG

MASK = "bd646baa5c87facaf80f6d389adde5d6277f3928791e5bed007879d499e36ede"
PACK = "e21cc6819501428baef9ba7c931ac5c8fe260f4598afcb28ed03f078359a9334"
GEO = "67ac0ff70a39b22374997e5afe7aad6f933dc58dc4110b7e3fe269a21c624e8c"
AUX = (
    "3di",
    "cs219",
    "backbone_torsion",
    "bond_angle",
    "sidechain_torsion",
    "distance_global",
    "distance_long",
)


def verify(summary, curve, records, rows, recipe):
    sig = summary["signature"]
    expected = dict(
        arm="joint",
        preset=dict(width=768, layers=16, heads=12, feedforward=3072, rank=128),
        losses=8,
        mlm_weight=0.2,
        seed=7,
        batch=98304,
        loss_version=9,
        distance_mode="full",
        pack=PACK,
        geo=GEO,
        proteins=rows,
        recipe=recipe,
        foldcomp_heads=list(AUX[2:5]),
    )
    if (
        any(sig.get(k) != v for k, v in expected.items())
        or sig != curve["signature"]
        or summary["mask_hash"] != MASK
        or curve["mask_hash"] != MASK
        or len(curve["masked_by_protein"]) != 5000
        or sum(curve["masked_by_protein"]) != 214270
    ):
        raise ValueError("Benchmark settings or validation masks changed")
    if bool(sig.get("gated_skip", False)) != recipe.startswith("skip-"):
        raise ValueError("Gated skip setting changed")
    if bool(sig.get("two_streams", False)) != ("streams" in recipe):
        raise ValueError("Residual streams setting changed")
    if bool(sig.get("engram", False)) != ("engram" in recipe):
        raise ValueError("Engram setting changed")
    points = curve["points"]
    if rows == 15_000_000:
        exposure, final_step = TOKENS + EXTRA_TOKENS, 48522
        marks = (0, 1, 2, *range(5, 101, 5))
        if (
            recipe != "engram-groups-mixed"
            or sig.get("extra_pack") != EXTRA_PACK
            or sig.get("extra_geo") != EXTRA_GEO
            or sig.get("fresh") is not True
            or sig.get("muon_peak") != 0.012
            or sig.get("stop_at_target") is not False
            or len(points) != len(marks) + 1
        ):
            raise ValueError("Unexpected 15M training schedule or inputs")
        # A separate milestone falls between the 30% and 35% checks.
        index = marks.index(35)
        p = points[index]
        if (p["step"], p["tokens"], p["proteins"]) != (16478, TOKENS, 5000000):
            raise ValueError("Missing or incorrect 5M milestone")
        points = points[:index] + points[index + 1 :]
    elif rows == 5_000_000:
        exposure, final_step = 1419835055, 16478
        marks = (0, 1, 2, *range(5, 101, 5))
    elif rows == 1_000_000:
        exposure, final_step = 282385238, 3295
        marks = (
            (0, 10, 25, 50, 75, 80, 85, 90, 95, 100)
            if sig.get("stop_at_target")
            else (0, 10, 25, 50, 75, 100)
        )
    else:
        raise ValueError("Unknown training scale")
    if sig["tokens"] != exposure:
        raise ValueError("Training schedule changed")
    if not 2 <= len(points) <= len(marks) or any(
        not 0 <= p["tokens"] * 100 - mark * sig["tokens"] < 100 * sig["batch"]
        for p, mark in zip(points, marks)
    ):
        raise ValueError("Unexpected validation cadence")
    if summary.get("stopped_at_target", False):
        if (
            not sig.get("stop_at_target")
            or not points[-1].get("target_reached")
            or points[-1]["masked_nll"] > 2.4991136020297073
            or any(p["masked_nll"] <= 2.4991136020297073 for p in points[:-1])
            or not 1 <= summary["step"] <= final_step
            or not 1 <= summary["seen"] <= rows
            or not 1 <= summary["residues"] <= sig["tokens"]
        ):
            raise ValueError("Invalid first target")
    elif (
        summary["step"] != final_step
        or len(points) != len(marks)
        or summary.get("seen", rows) != rows
        or summary.get("residues", exposure) != exposure
    ):
        raise ValueError("Incomplete run")
    steps = [1, *range(50, summary["step"], 50), summary["step"]]
    if [r["step"] for r in records] != steps:
        raise ValueError("Incomplete training log")
    for record in records:
        expected_loss = 0.2 * record["mlm"] + 0.8 * sum(record[k] for k in AUX) / 7
        if not math.isclose(expected_loss, record["total_loss"], rel_tol=2e-6):
            raise ValueError("Weights differ from eight-loss target")
    points = curve["points"]
    for end in (records[-1], points[-1]):
        if (end["step"], end["tokens"], end["proteins"]) != (
            summary["step"],
            summary.get("residues", sig["tokens"]),
            summary.get("seen", rows),
        ):
            raise ValueError("Incomplete run")
    if summary["nll"] != points[-1]["masked_nll"] or not math.isfinite(summary["nll"]):
        raise ValueError("Invalid endpoint")
    return points


def read_job(api, job):
    env = job.environment
    repo = env["OUTPUT_REPO"]
    recipe = env["RECIPE"]
    rows = int(env["TRAIN_ROWS"])
    info = api.model_info(repo)
    prefix = "runs/" + recipe + "/"
    files = {f.rfilename for f in info.siblings}
    if not {prefix + "final.pt", prefix + "latest.pt"} <= files:
        raise ValueError("Missing weights")
    if rows == 15_000_000 and prefix + "at_5m.pt" not in files:
        raise ValueError("Missing 5M milestone weights")

    def get(file):
        return Path(hf_hub_download(repo, prefix + file, revision=info.sha)).read_text()

    summary = json.loads(get("summary.json"))
    curve = json.loads(get("validation_curve.json"))
    log = [json.loads(line) for line in get("steps.jsonl").splitlines()]
    points = verify(summary, curve, log, rows, recipe)
    if env["CODE_REV"] != summary["code"]:
        raise ValueError("Code revision mismatch")
    hits = [p for p in points if p["masked_nll"] <= 2.4991136020297073]
    if (
        hits
        and (rows == 5_000_000 or summary.get("stopped_at_target"))
        and prefix + "target.pt" not in files
    ):
        raise ValueError("Missing time-to-target weights")
    tail = summary.get("tail_nll", "")
    if tail != "":
        if not math.isfinite(tail) or summary["tail_count"] != 63:
            raise ValueError("Invalid tail average")
        if tail < summary["nll"] and prefix + "tail.pt" not in files:
            raise ValueError("Missing averaged weights")
    window = log[-21:-1]
    result = dict(
        proteins=rows,
        recipe=recipe,
        steps=summary["step"],
        residues=points[-1]["tokens"],
        seen=points[-1]["proteins"],
        stopped_at_target=summary.get("stopped_at_target", False),
        nll=summary["nll"],
        train_s=round(summary["elapsed_s"], 3),
        job_s=job.durations.running_secs,
        tail_nll=tail,
        tail_elapsed_s=round(summary["tail_elapsed_s"], 3) if tail != "" else "",
        **{
            "train_" + metric: sum(r[metric] for r in window) / len(window)
            for metric in ("total_loss", "mlm", *AUX)
        },
        first_target_step=hits[0]["step"] if hits else "",
        first_target_train_s=hits[0]["elapsed_s"] if hits else "",
        first_target_proteins=hits[0]["proteins"] if hits else "",
        peak_GB=round(summary["peak_GB"], 3),
        reserved_GB=round(summary["reserved_GB"], 3),
    )
    return result, [
        dict(
            proteins=rows,
            recipe=recipe,
            step=p["step"],
            residues=p["tokens"],
            seen=p["proteins"],
            nll=p["masked_nll"],
            elapsed_s=p["elapsed_s"],
        )
        for p in points
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    api = HfApi()
    results, curves = [], []
    for job in api.list_jobs(namespace=api.whoami()["name"]):
        if (job.environment or {}).get(
            "SPEEDRUN"
        ) != TAG or job.status.stage != "COMPLETED":
            continue
        result, curve = read_job(api, job)
        print(result, flush=True)
        results.append(result)
        curves.extend(curve)
    if not results:
        raise SystemExit("No completed runs")
    args.out.mkdir(exist_ok=True, parents=True)
    for name, rows in [("results", results), ("curves", curves)]:
        with (args.out / (name + ".csv")).open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(
                sorted(
                    rows, key=lambda x: (x["proteins"], x["recipe"], x.get("step", 0))
                )
            )


if __name__ == "__main__":
    main()
