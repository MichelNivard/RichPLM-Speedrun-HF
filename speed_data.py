"""Restore the original 5M benchmark. Adapted from paired_store.py in its train archive."""

import hashlib
import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import zstandard as zstd
from huggingface_hub import hf_hub_download

from fetch import sha256

BLOCK = 4 << 20


def retry(fn, *args, **kwargs):
    for attempt in range(6):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            if attempt == 5:
                raise
            print("Transfer retry", type(e).__name__, attempt + 1, flush=True)
            time.sleep(2**attempt)


def restore(root, inv, reader, rows=5_000_000):
    root.mkdir(exist_ok=True, parents=True)
    tasks = []
    for name, spec in inv["files"].items():
        path = root / name
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            f.truncate(spec["size"])
        offset = 0
        for p in spec["pieces"]:
            if offset != p["offset"] or Path(p["part"]).name != p["part"]:
                raise ValueError(name)
            tasks.append((path, p))
            offset += p["length"]
        if offset != spec["size"]:
            raise ValueError(name)

    def decode(task):
        path, p = task
        with tempfile.TemporaryDirectory(dir=root) as cache:
            src = reader(p["part"], cache)
            digest = hashlib.sha256()
            with src.open("rb") as f, path.open("r+b") as out:
                out.seek(p["offset"])
                n = 0
                with zstd.ZstdDecompressor().stream_reader(f) as stream:
                    while block := stream.read(BLOCK):
                        n += len(block)
                        if n > p["length"]:
                            raise ValueError(p["part"])
                        digest.update(block)
                        out.write(block)
            if n != p["length"] or digest.hexdigest() != p["sha256"]:
                raise ValueError("Invalid pack chunk " + p["part"])

    if rows == 1_000_000:
        # Decode complete verified frames, including the frame crossing the prefix.
        # Offsets and coordinate pointers are validated before deriving byte ranges.
        import numpy as np

        sizes = {}
        for file in ("train/offsets.bin", "geometry/train.ptr"):
            index = [t for t in tasks if t[0] == root / file]
            for t in index:
                retry(decode, t)
                tasks.remove(t)
        offsets = np.memmap(root / "train/offsets.bin", "<i8", mode="r")
        ptr = np.memmap(root / "geometry/train.ptr", "<i8", mode="r")[:rows]
        if len(offsets) != 5_000_001 or offsets[-1] != TOKENS:
            raise ValueError("Unexpected offsets")
        n = int(offsets[rows])
        if np.any((ptr >= 0) & (ptr + np.diff(offsets[: rows + 1]) > n)):
            raise ValueError("Coordinates outside prefix")
        sizes.update(
            {
                "train/offsets.bin": (rows + 1) * 8,
                "geometry/train.ptr": rows * 8,
                "geometry/train.xyz": n * 6,
            }
        )
        del ptr, offsets
        for key in ("aa", "ss", "cs219"):
            sizes[f"train/{key}.bin"] = n
        for key, width in (
            ("bond_angle", 3),
            ("backbone_torsion", 3),
            ("sidechain_torsion", 11),
        ):
            sizes[f"train/{key}.f32"] = n * width * 4
        tasks = [
            (f, t)
            for f, t in tasks
            if t["offset"] < sizes.get(str(f.relative_to(root)), float("inf"))
        ]
    elif rows != 5_000_000:
        raise ValueError("Invalid training count")
    with ThreadPoolExecutor(14) as pool:
        for i, _ in enumerate(pool.map(lambda task: retry(decode, task), tasks), 1):
            if i % 10 == 0:
                print("Verified", i, "/", len(tasks), flush=True)
    if rows == 1_000_000:
        for name, size in sizes.items():
            with (root / name).open("r+b") as f:
                f.truncate(size)
    if (
        sha256(root / "manifest.json") != inv["manifest"]
        or sha256(root / "geometry/manifest.json") != inv["geometry"]
    ):
        raise ValueError("Pack identity mismatch")


def retrieve(root, rows):
    def read(name, cache=None):
        return Path(
            hf_hub_download(
                REPO, "prepared/" + name, revision=REVISION, cache_dir=cache
            )
        )

    index = retry(read, "inventory.json")
    if sha256(index) != INVENTORY:
        raise ValueError("5M inventory differs from the original experiment")
    inv = json.loads(index.read_bytes())
    restore(root, inv, read, rows)
    return json.loads((root / "manifest.json").read_bytes())


REPO = "MichelNivard/RichPLM-UniRef90-5M-H200-Foldcomp"
REVISION = "38104fe2af4d361b993ff042d0b95ff530a9e108"
INVENTORY = "2ab565f6eb97644df93fb67bbf980b43ba9f10526fb0171f67e26a12ae78381d"
PACK = "e21cc6819501428baef9ba7c931ac5c8fe260f4598afcb28ed03f078359a9334"
MASK = "bd646baa5c87facaf80f6d389adde5d6277f3928791e5bed007879d499e36ede"
TOKENS = 1_419_835_055
