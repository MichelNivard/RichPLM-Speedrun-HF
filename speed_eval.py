"""Replay the three archived 15M checks on one verified final speedrun checkpoint."""

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, get_token, hf_hub_download

from fetch import sha256
from speed_data import REPO, REVISION, retry

ROOT = Path(__file__).resolve().parent
RECIPE = "engram-groups-mixed"
WEIGHTS = "runs/" + RECIPE + "/final.pt"
PANELS = {
    "external": (
        "eval15-external-1",
        "40b508c839f8b2538f5aeb78dcfb40c35ec2b2b66de5f8bcd2bcaa869b8849d2",
        "eval15_external.py",
    ),
    "contacts": (
        "contact15-score-1",
        "cc5b0b326ca36970e717ba85a6abb971a246b5a70837a065afc1d6d953d77e61",
        "unseen_score.py",
    ),
    "internal": (
        "eval15-internal-1",
        "2e8183cf0da94fa5fc6ea42158bde31c3def6d2dfbc5da66785d90cc299cb499",
        "eval15_probes.py",
    ),
}


def edit(path, old, new, n=1):
    text = path.read_text()
    if text.count(old) != n:
        raise ValueError(f"Unexpected source in {path.name}: {old}")
    path.write_text(text.replace(old, new))


def prepare(panel, archive, dst):
    """Adapt only checkpoint and path handling, retaining pinned assay and probe code."""
    _, digest, entry = PANELS[panel]
    if sha256(archive) != digest:
        raise ValueError("Archived evaluator changed")
    with tarfile.open(archive) as tar:
        tar.extractall(dst, filter="data")
    shared = dst / "eval15_shared.py"
    edit(
        shared,
        "REPO='MichelNivard/RichPLM-UniRef90-5M-H200-Foldcomp'",
        f"REPO={REPO!r}\nDEST=os.environ['OUTPUT_REPO']",
    )
    edit(shared, "USER=REPO.split", "USER=DEST.split")
    edit(shared, "REV='99a48e68553b0c6da140bc33fe381da5da3ba472'", f"REV={REVISION!r}")
    edit(shared, "api.model_info,REPO", "api.model_info,DEST", 2)
    edit(shared, "api.upload_folder,repo_id=REPO", "api.upload_folder,repo_id=DEST")
    edit(
        shared,
        "ARMS=('mlm','base','extended')",
        "ARMS=('speedrun',)\nMODEL_SHA={'speedrun':os.environ['MODEL_SHA']}",
    )
    edit(
        shared,
        "retry(get,'continuation/runs/'+arm+'/final.pt')",
        f"retry(hf_hub_download,DEST,{WEIGHTS!r},revision=os.environ['MODEL_REV'])",
    )
    mod = dst / "pilot" if panel == "external" else dst
    # Keep the original protocol for evaluation and the new architecture definitions for loading.
    shutil.copyfile(ROOT / "protocol.py", mod / "speed_protocol.py")
    shutil.copyfile(ROOT / "model.py", mod / "model.py")
    edit(mod / "model.py", "from protocol import", "from speed_protocol import", 2)
    if panel in ("external", "contacts"):
        edit(dst / entry, "pack=pack,geo=geom", "extra_pack=pack,extra_geo=geom")
        edit(
            dst / entry,
            "tokens=2754376593",
            f"tokens=4174211648,proteins=15000000,recipe={RECIPE!r},fresh=True,engram=True",
        )
        edit(dst / entry, "if arm=='extended'", "if arm=='speedrun'")
        edit(
            dst / entry,
            "[32044,2754376593,0,32044,10000000]",
            "[48522,4174211648,0,48522,15000000]",
        )
    if panel == "contacts":
        edit(
            dst / "unseen_probe.py",
            'if arm not in ("mlm", "base", "extended"):',
            'if arm != "speedrun":',
        )
        # All-depth extraction bypasses encode(). The archived first-step equivalence check stays on.
        edit(
            dst / "unseen_probe.py",
            "    hidden = torch.empty(",
            "    x = x + model.engram(ids, valid)\n    hidden = torch.empty(",
        )
    if panel == "internal":
        edit(
            dst / "evaluate.py",
            'ck["signature"]["pack"]',
            'ck["signature"]["extra_pack"]',
            2,
        )
        edit(
            dst / "eval15_internal.py",
            'ARMS = ("mlm", "base", "extended")',
            'ARMS = ("speedrun",)',
        )
        # No pairwise bootstrap. The historical arms already have saved results.
        edit(
            dst / "eval15_internal.py",
            "return aggregate(models, out, split, tracks, geometry)",
            "return",
        )
    for f in dst.rglob("*.py"):
        compile(f.read_bytes(), str(f), "exec")
    return dst / entry


def worker():
    for panel in os.environ["PANELS"].split(","):
        name = PANELS[panel][0]
        archive = retry(
            hf_hub_download, REPO, "source/" + name + ".tar.gz", revision=REVISION
        )
        entry = prepare(panel, archive, ROOT / panel)
        print("PINNED_PANEL", panel, REVISION, os.environ["MODEL_REV"], flush=True)
        subprocess.run([sys.executable, "-u", str(entry)], cwd=entry.parent, check=True)


def bundle(api, repo):
    with tempfile.TemporaryDirectory() as td:
        archive = Path(td) / "score-speed.tar.gz"
        with tarfile.open(archive, "w:gz") as t:
            for filename in (
                "speed_eval.py",
                "model.py",
                "protocol.py",
                "fetch.py",
                "speed_data.py",
            ):
                t.add(ROOT / filename, arcname=filename, recursive=False)
        r = api.upload_file(
            repo_id=repo,
            path_or_fileobj=archive,
            path_in_repo="source/" + archive.name,
            commit_message="Pin 15M evaluation adapter",
        )
        return r.oid, sha256(archive)


def submit():
    import math

    from speed_report import read_job
    from speedrun import PRICE, SETUP, TAG, accounted_seconds, check_price

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", help="Completed 15M training job ID")
    p.add_argument("--panels", nargs="+", choices=PANELS, default=list(PANELS))
    p.add_argument("--minutes", type=int, default=32)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    api = HfApi()
    user = api.whoami()["name"]
    job = api.inspect_job(job_id=args.job, namespace=user)
    env = job.environment
    if (
        job.status.stage != "COMPLETED"
        or env.get("SPEEDRUN") != TAG
        or env.get("TRAIN_ROWS") != "15000000"
        or env.get("RECIPE") != RECIPE
    ):
        p.error("Expected a complete 15M speedrun")
    repo = env["OUTPUT_REPO"]
    if repo.split("/")[0] != user or not api.model_info(repo).private or repo == REPO:
        p.error("Expected a personal private destination")
    result, _ = read_job(api, job)
    print("VERIFIED", result, flush=True)
    info = api.model_info(repo, files_metadata=True)
    digest = next(f.lfs.sha256 for f in info.siblings if f.rfilename == WEIGHTS)

    def budget():
        used = 0
        for j in api.list_jobs(namespace=user):
            if (j.environment or {}).get("SCORE_SPEED") != TAG:
                continue
            seconds = accounted_seconds(j)
            if (
                j.flavor != "h200"
                or j.status.stage
                not in ("COMPLETED", "CANCELED", "CANCELLED", "ERROR", "FAILED")
                or not seconds
            ):
                p.error("Another scoring job is active or unmetered")
            if j.status.stage == "COMPLETED" and set(
                j.environment["PANELS"].split(",")
            ) & set(args.panels):
                p.error("These scores are already available")
            used += math.ceil(seconds / 60) + 2
        check_price(
            next(h for h in api.list_jobs_hardware() if h.name == "h200"), "h200"
        )
        cost = (args.minutes + 2) * PRICE
        if (
            args.minutes < 1
            or used * PRICE + cost > 5_000_000
            or api.get_credits().balance_usd < cost / 1e6
        ):
            p.error("Evaluation cap or available balance exceeded")
        print(
            "Reserved dollars including earlier scoring:",
            (used * PRICE + cost) / 1e6,
            flush=True,
        )

    budget()
    if not args.execute:
        print("Dry run. Supply --execute to submit.")
        return
    rev, sha = bundle(api, repo)
    settings = dict(
        OUTPUT_REPO=repo,
        PHASE="score-speed",
        CODE_SHA=sha,
        CODE_REV=rev,
        MODEL_SHA=digest,
        MODEL_REV=info.sha,
        INPUT_REV=REVISION,
        SCORE_SPEED=TAG,
        PANELS=",".join(dict.fromkeys(args.panels)),
        TIME_LIMIT_MIN=str(args.minutes),
        DISK_GB="240",
        HF_HOME="/work/hf",
        HF_HUB_DISABLE_XET="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        HF_HUB_DOWNLOAD_TIMEOUT="330",
        HF_HUB_ETAG_TIMEOUT="50",
        MKL_NUM_THREADS="4",
        OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="4",
        PYTHONUNBUFFERED="1",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )
    cmd = (
        "unset PIP_CONSTRAINT\n"
        + SETUP
        + "python -m pip install -q --disable-pip-version-check --retries 4 scipy==1.15.3 scikit-learn==1.6.1\nexec python -u speed_eval.py --worker"
    )
    budget()
    j = api.run_job(
        image="nvcr.io/nvidia/pytorch:25.06-py3",
        command=["bash", "-ec", cmd],
        flavor="h200",
        env=settings,
        secrets={"HF_TOKEN": get_token()},
        timeout=f"{args.minutes}m",
        scheduling_timeout="2h",
        attempts=1,
        name="richplm-eight-15m-validation",
        namespace=user,
    )
    print(j.id, j.url, j.status.stage, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        worker()
    else:
        submit()
