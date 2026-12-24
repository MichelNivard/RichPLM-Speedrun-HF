"""Submit one eight-loss job. Caps are $25 each at 1M and 5M, $15 at 15M."""

import argparse
import math
import re
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi, get_token

from fetch import sha256
from hf_stage import BOOTSTRAP, PRICES, check_price

ROOT = Path(__file__).resolve().parent
SOURCE = "speed_te speed_muon speed_data speed_model speed_train speed_worker speedrun hf_train hf_stage train model objectives batches parallel validation protocol fetch".split()
SETUP = BOOTSTRAP.split("exec bash")[0].replace(
    "huggingface_hub==2.7.0", "huggingface_hub==2.8.0 zstandard==0.25.0"
)
TAG = "richplm-eight-dec24"
PRICE = PRICES["h200"]
CAP = 25_000_000


def bundle(api, repo):
    with tempfile.TemporaryDirectory() as td:
        archive = Path(td) / "speed.tar.gz"
        with tarfile.open(archive, "w:gz") as t:
            for name in SOURCE:
                path = ROOT / (name + ".py")
                compile(path.read_bytes(), path.name, "exec")
                t.add(path, arcname=path.name, recursive=False)
        digest = sha256(archive)
        info = api.upload_file(
            repo_id=repo,
            path_or_fileobj=archive,
            path_in_repo="source/speed.tar.gz",
            commit_message="Pin benchmark code",
        )
        return info.oid, digest


def accounted_seconds(j):
    """HF may omit both finish time and duration after a user cancellation."""
    duration = getattr(getattr(j, "durations", None), "running_secs", None)
    if (
        getattr(getattr(j, "status", None), "stage", None)
        not in ("CANCELED", "CANCELLED")
        or duration
    ):
        return duration
    start = getattr(j, "started_at", None) or getattr(j, "created_at", None)
    if not start or not re.fullmatch("[a-zA-Z0-9_-]+", j.id):
        return None
    # The first time a terminal status was seen is an upper bound on the stop time.
    stop = getattr(j, "finished_at", None)
    if not stop:
        path = Path.home() / ".cache" / "richplm-speedrun" / (j.id + ".stop")
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("x") as f:
                f.write(datetime.now(timezone.utc).isoformat())
        except FileExistsError:
            pass
        stop = datetime.fromisoformat(path.read_text())
    return math.ceil((stop - start).total_seconds())


def reserve(jobs, rows):
    # Release unused time for successful or canceled metered jobs. Keep an
    # extra two minutes per worker even after completion.
    minutes = 0
    for j in jobs:
        env = j.environment or {}
        if env.get("SPEEDRUN") == TAG and env.get("TRAIN_ROWS") == str(rows):
            if j.flavor != "h200":
                raise ValueError("Unexpected hardware in ledger")
            duration = accounted_seconds(j)
            state = getattr(getattr(j, "status", None), "stage", None)
            if (
                state in ("COMPLETED", "CANCELED", "CANCELLED")
                and duration
                and duration > 0
            ):
                minutes += math.ceil(duration / 60) + 2
            else:
                minutes += int(env["TIME_LIMIT_MIN"]) + 2
    return minutes


def completed_screen(api, user, recipe):
    """Return a verified, completed 1M result for this recipe, never a live job."""
    from speed_report import read_job

    for j in api.list_jobs(namespace=user):
        env = j.environment or {}
        if (
            env.get("SPEEDRUN") == TAG
            and env.get("TRAIN_ROWS") == "1000000"
            and env.get("RECIPE") == recipe
            and j.status.stage == "COMPLETED"
        ):
            result, _ = read_job(api, j)
            return result
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scale", choices=("1m", "5m", "15m"))
    p.add_argument(
        "recipe",
        choices=(
            "reference",
            "packed",
            "nodrop",
            "fp8",
            "fused",
            "muon",
            "muon12",
            "muon-nodrop",
            "muon-fp8",
            "muon12-fp8",
            "muon-fused",
            "mixed",
            "muon-mixed",
            "normuon-mixed",
            "muon18-mixed",
            "groups-mixed",
            "engram-groups-mixed",
            "engram-mixed",
            "streams-mixed",
            "skip-engram-groups-mixed",
            "polar-engram-groups-mixed",
            "paired-engram-groups-mixed",
            "muon12-mixed",
        ),
    )
    p.add_argument("--repo", required=True)
    p.add_argument("--minutes", type=int)
    p.add_argument("--execute", action="store_true")
    p.add_argument(
        "--stop-at-target",
        action="store_true",
        help="Stop training at the first validation NLL at or below 2.4991136020297073",
    )
    a = p.parse_args()
    api = HfApi()
    user = api.whoami()["name"]
    if not re.fullmatch(re.escape(user) + "/[A-Za-z0-9._-]+", a.repo):
        p.error("Choose your personal namespace")
    rows = int(a.scale[:-1]) * 1_000_000
    long_run = rows == 15_000_000
    if long_run and (a.recipe != "engram-groups-mixed" or a.stop_at_target):
        p.error("15M uses engram-groups-mixed and runs to completion")
    cap = 15_000_000 if long_run else CAP
    buffer = 1 if long_run else 2
    if rows == 5_000_000 and a.recipe.endswith("fp8"):
        p.error("Full-stack FP8 is a 1M diagnostic. Use a mixed or BF16 recipe at 5M.")
    minutes = (
        a.minutes
        if a.minutes is not None
        else (179 if long_run else 24 if rows == 1_000_000 else 85)
    )
    if not 1 <= minutes <= (179 if long_run else 110):
        p.error("Invalid time limit")

    def budget():
        used = reserve(api.list_jobs(namespace=user), rows)
        if long_run and used:
            p.error("Only one 15M job authorized")
        total = (used + minutes + buffer) * PRICE
        print(
            f"{a.scale} reserved including this job: ${total / 1e6:.4f} of ${cap / 1e6:g}",
            flush=True,
        )
        if (
            total > cap
            or api.get_credits().balance_usd < (minutes + buffer) * PRICE / 1e6
        ):
            p.error("Budget or balance insufficient")
        check_price(
            next(h for h in api.list_jobs_hardware() if h.name == "h200"), "h200"
        )

    budget()
    if api.repo_exists(a.repo):
        p.error("Choose an unused repository")
    if not a.execute:
        print("Dry run. Supply --execute to submit.")
        return
    if rows >= 5_000_000:
        result = completed_screen(api, user, a.recipe)
        if result is None:
            p.error(
                "Complete the matching 1M screen and review its loss and wall time before submitting a larger job."
            )
        print(
            f"Verified 1M screen {a.recipe} NLL {result['nll']:.6f} in {result['job_s']} s",
            flush=True,
        )
    api.create_repo(a.repo, private=True, exist_ok=False)
    rev, digest = bundle(api, a.repo)
    env = dict(
        OUTPUT_REPO=a.repo,
        CODE_REV=rev,
        CODE_SHA=digest,
        DISK_GB="420" if long_run else "150",
        PHASE="speed",
        SPEEDRUN=TAG,
        RECIPE=a.recipe,
        STOP_AT_TARGET=str(int(a.stop_at_target)),
        TRAIN_ROWS=str(rows),
        TIME_LIMIT_MIN=str(minutes),
        HF_HOME="/work/hf",
        HF_HUB_DISABLE_XET="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DOWNLOAD_TIMEOUT="300",
        HF_HUB_ETAG_TIMEOUT="60",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="2",
        TORCHINDUCTOR_COMPILE_THREADS="4",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        PYTHONUNBUFFERED="1",
    )
    budget()
    cmd = "unset PIP_CONSTRAINT\n" + SETUP + "exec python -u speed_worker.py"
    job = api.run_job(
        image="nvcr.io/nvidia/pytorch:25.06-py3",
        command=["bash", "-ec", cmd],
        flavor="h200",
        env=env,
        secrets={"HF_TOKEN": get_token()},
        timeout=f"{minutes}m",
        scheduling_timeout="2h",
        attempts=1,
        name=f"richplm-eight-{a.scale}-{a.recipe}",
        namespace=user,
    )
    print(job.id, job.url, job.status.stage, flush=True)


if __name__ == "__main__":
    main()
