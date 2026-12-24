"""One private H200 output and one timed single-GPU training run."""

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfApi

from hf_train import checkpoint, upload
from speed_data import retrieve, retry


def main():
    e = os.environ
    repo, recipe = e["OUTPUT_REPO"], e["RECIPE"]
    api = HfApi()
    if (
        not retry(api.model_info, repo).private
        or api.whoami()["name"] != repo.split("/")[0]
    ):
        raise ValueError("Expected a personal private repository")
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    ).strip()
    if "H200" not in gpu or "\n" in gpu:
        raise ValueError(gpu)
    start = int(e["RICHPLM_START_EPOCH"])
    retrieve(Path("/work/pack"), min(5_000_000, int(e["TRAIN_ROWS"])))
    print("DATA_READY", gpu, recipe, time.time() - start, flush=True)
    folder = Path("/work/runs") / recipe
    with ThreadPoolExecutor(1) as pool:
        child = subprocess.Popen([sys.executable, "-u", "speed_train.py"])
        last = time.monotonic()
        task = None
        try:
            while child.poll() is None:
                time.sleep(2)
                if (
                    time.monotonic() - last > 600
                    and (folder / "latest.pt").is_file()
                    and (task is None or task.done())
                ):
                    if task and task.exception():
                        print("Checkpoint upload failed. Retrying at next interval.")
                    task = pool.submit(checkpoint, repo, folder)
                    last = time.monotonic()
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait()
    if child.returncode:
        if folder.is_dir():
            upload(repo, folder, "runs/" + recipe, "Preserve partial run")
        raise RuntimeError(f"Training exited with code {child.returncode}")
    path = folder / "summary.json"
    summary = json.loads(path.read_text())
    summary.update(before_upload_s=time.time() - start, code=e["CODE_REV"])
    path.write_text(json.dumps(summary, indent=2))
    upload(repo, folder, "runs/" + recipe, "Save final weights and eight-loss results")
    print("UPLOADED", recipe, time.time() - start, flush=True)


if __name__ == "__main__":
    main()
