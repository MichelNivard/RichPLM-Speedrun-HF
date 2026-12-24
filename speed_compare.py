"""Verify matching panels and reproduce archived estimates before adding speedrun scores."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi, hf_hub_download
from sklearn.metrics import average_precision_score

from fetch import sha256
from speed_data import REPO, REVISION, retry
from speed_eval import WEIGHTS

# Only these fields may differ between the matched external records.
OUTPUTS = {
    "dms": {"rho"},
    "ec": {"embedding_exact", "embedding_level3"},
    "tape": {"top1", "top5"},
    "loc": {"scores"},
}
POSITION = [48522, 4174211648, 0, 48522, 15000000]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def external_score(task, group, metric, cases):
    rows = [
        r
        for r in cases
        if group in ("all", r["context"], r.get("identity_bin"), r.get("split"))
        or (
            group == "full_activity"
            and r["context"] == "full"
            and r["category"] == "Activity"
        )
    ]
    if task == "dms":
        # Equal weight for each category, then each protein, then each assay.
        groups = defaultdict(lambda: defaultdict(list))
        for r in rows:
            require(r["rho"] is not None, "Undefined assay correlation")
            groups[r["category"]][r["group"]].append(r["rho"])
        value = np.mean(
            [np.mean([np.mean(v) for v in group.values()]) for group in groups.values()]
        )
    elif task == "loc":
        y = np.array([r["target"] for r in rows])
        scores = np.array([r["scores"] for r in rows])
        keep = (y.sum(0) > 0) & (y.sum(0) < len(rows))
        value = average_precision_score(y[:, keep], scores[:, keep], average="macro")
    else:
        value = np.mean([r[metric] for r in rows])
    return len(rows), float(value)


def matched(a, b, fields):
    for k in fields:
        require(a[k] == b[k], f"Unmatched field {k}")


def compare(old, new, digest):
    def read(path):
        return json.loads(path.read_bytes())

    def table(path):
        with path.open() as f:
            return list(csv.DictReader(f))

    out = []

    def add(key, prior, n, value):
        panel, task, group, metric = key
        require(math.isfinite(value) and n == prior["n"], ("Coverage", key, n, prior))
        out.append(
            dict(
                panel=panel,
                task=task,
                group=group,
                metric=metric,
                **prior,
                speedrun=value,
                delta_vs_eight=value - prior["eight"],
            )
        )

    rows = defaultdict(dict)
    for r in table(old("comparison/results.csv")):
        key = tuple(r[k] for k in ("panel", "task", "group", "metric"))
        row = rows[key]
        row["n"] = int(r["n"])
        for arm, field in zip(
            r["contrast"].split("_minus_"), ("first", "second"), strict=True
        ):
            name = {"mlm": "mlm", "base": "five", "extended": "eight"}[arm]
            value = float(r[field])
            require(
                math.isclose(row.setdefault(name, value), value, abs_tol=1e-10), key
            )
    audit = read(old("overlap/similarity.json"))
    exclude = {
        "full": set(),
        "exclude_exact": set(audit["exact"]["train"]),
        "exclude_similar": set(audit["exact_or_hit"]),
    }
    require([len(v) for v in exclude.values()] == [0, 245, 3621], "Wrong overlap audit")
    for task, outputs in OUTPUTS.items():
        ref = read(old(f"external/{task}/extended.json"))
        run = read(new(f"external/{task}/speedrun.json"))
        require(
            run["position"] == POSITION
            and run["checkpoint"] == digest
            and run["arm"] == "speedrun",
            task,
        )
        matched(
            ref,
            run,
            (
                "task",
                "catalog",
                "baseline",
                "batch",
                "n",
                "protocol",
                "inference_dtype",
            ),
        )
        for a, b in zip(ref["rows"], run["rows"], strict=True):
            require(a.keys() == b.keys(), task)
            matched(a, b, a.keys() - outputs)
        for key, prior in rows.items():
            panel, t, group, metric = key
            if t != task:
                continue

            def score(data):
                return external_score(
                    task,
                    group,
                    metric,
                    [
                        r
                        for r in data["rows"]
                        if r["sequence_sha256"] not in exclude[panel]
                    ],
                )

            n, reference = score(ref)
            require(
                n == prior["n"]
                and math.isclose(reference, prior["eight"], abs_tol=1e-9),
                (key, n, reference, prior),
            )
            add(key, prior, *score(run))
    for split in ("test", "valid"):
        ref = read(old(f"internal/{split}/extended/summary.json"))
        run = read(new(f"internal/{split}/speedrun/summary.json"))
        matched(
            ref,
            run,
            (
                "pack",
                "geom",
                "split",
                "mask_hash",
                "proteins",
                "scored_contacts",
                "scored_3di",
                "scored_cs219",
                "probe_steps",
                "probe_distance_mode",
                "seed",
                "training_loss_version",
                "arm",
            ),
        )
        require(
            run["train_position"] == POSITION and run["checkpoint_sha256"] == digest,
            split,
        )
        for key, prior in rows.items():
            panel, t, _, metric = key
            if t == "internal" and panel == split:
                require(math.isclose(ref[metric], prior["eight"], abs_tol=1e-9), key)
                add(key, prior, prior["n"], run[metric])
        for angle, a in ref["native_foldcomp"].items():
            b = run["native_foldcomp"][angle]
            matched(a, b, ("labels", "masked_labels"))
            for group, prefix in [("all", ""), ("selected", "masked_")]:
                metric = prefix + "mae_degrees"
                n = a[prefix + "labels"]
                add(
                    (split, angle, group, metric),
                    dict(n=n, mlm="", five="", eight=a[metric]),
                    n,
                    b[metric],
                )
    prefix = "unseen-contacts/"
    manifest = old(prefix + "pack/manifest.json")
    indices = read(manifest)["experimental_clean_indices"]
    prior_contacts = defaultdict(lambda: dict(mlm=""))
    for r in table(old(prefix + "comparison/precision.csv")):
        row = prior_contacts[(r["panel"], r["readout"])]
        row["n"] = int(r["n"])
        row[{"mlm": "mlm", "base": "five", "extended": "eight"}[r["model"]]] = float(
            r["estimate"]
        )
    ref = read(old(prefix + "results/extended/summary.json"))
    run = read(new(prefix + "results/speedrun/summary.json"))
    require(
        run["checkpoint_sha256"] == digest and run["pack_sha256"] == sha256(manifest),
        "Wrong contact inputs",
    )
    matched(
        ref,
        run,
        (
            "exposures",
            "pack_sha256",
            "seed",
            "padded_budget",
            "probe_rank",
            "precision",
            "matmul",
            "layer_probe_step",
            "train_pool",
            "train_usable",
            "native_rank",
        ),
    )
    for split in ("test", "experimental"):
        path = new(prefix + f"results/speedrun/{split}.npz")
        require(sha256(path) == run["files"][split], "Invalid contact output")
        with np.load(path, allow_pickle=False) as data:
            for (panel, metric), prior in prior_contacts.items():
                if panel.split("_")[0] != split:
                    continue
                x = data[metric]
                require(
                    len(x) == ref["panels"][split]["n"] and np.isfinite(x).all(),
                    "Missing contacts",
                )
                if panel == "experimental_screened":
                    x = x[indices]
                add(
                    (panel, "contacts", "L/5", metric), prior, len(x), float(np.mean(x))
                )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo")
    p.add_argument("output", type=Path)
    p.add_argument("--revision", default="main")
    args = p.parse_args()
    info = HfApi().model_info(args.repo, revision=args.revision, files_metadata=True)
    digest = next(f.lfs.sha256 for f in info.siblings if f.rfilename == WEIGHTS)

    def reader(repo, rev):
        return lambda path: Path(
            retry(hf_hub_download, repo, "evaluation-15m/" + path, revision=rev)
        )

    rows = compare(reader(REPO, REVISION), reader(args.repo, info.sha), digest)
    with args.output.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("Verified", len(rows), "endpoints", info.sha, digest)


if __name__ == "__main__":
    main()
