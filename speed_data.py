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
    elif rows not in (5_000_000, 10_000_000):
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
    extra = rows == 10_000_000
    prefix = "continuation/prepared/" if extra else "prepared/"

    def read(name, cache=None):
        return Path(
            hf_hub_download(REPO, prefix + name, revision=REVISION, cache_dir=cache)
        )

    index = retry(read, "inventory.json")
    if sha256(index) != (EXTRA_INVENTORY if extra else INVENTORY):
        raise ValueError("Training inventory differs from the original experiment")
    inv = json.loads(index.read_bytes())
    restore(root, inv, read, rows)
    return json.loads((root / "manifest.json").read_bytes())


REPO = "MichelNivard/RichPLM-UniRef90-15M-H200-Foldcomp"
REVISION = "38104fe2af4d361b993ff042d0b95ff530a9e108"
INVENTORY = "2ab565f6eb97644df93fb67bbf980b43ba9f10526fb0171f67e26a12ae78381d"
PACK = "e21cc6819501428baef9ba7c931ac5c8fe260f4598afcb28ed03f078359a9334"
MASK = "bd646baa5c87facaf80f6d389adde5d6277f3928791e5bed007879d499e36ede"
TOKENS = 1_419_835_055

EXTRA_INVENTORY = "73b40b92860a5bc5b1b19fd409fcd628b39e9005a15114819be2989b4ae18be6"
EXTRA_PACK = "56fb5f9c5b56b314de1794dc81aeb478b53f6ec93684d9f07f339131a0e799a7"
EXTRA_GEO = "4c203d4335cf90b038f629dfc17429c8f0f23d2eb861cc61479d476874da1f3d"
EXTRA_TOKENS = 2_754_376_593


def second_pack(root, original):
    info = retrieve(root, 10_000_000)
    if (
        sha256(root / "manifest.json") != EXTRA_PACK
        or sha256(root / "geometry/manifest.json") != EXTRA_GEO
        or info["parent_manifest_sha256"] != PACK
        or info["parent_excluded"] != 5_005_000
        or info["splits"]["valid"] != original["splits"]["valid"]
        or any(
            info["foldcomp"][k] != original["foldcomp"][k]
            for k in ("bond_mean", "bond_std")
        )
        or info["splits"]["train"]["tokens"] != EXTRA_TOKENS
    ):
        raise ValueError("Invalid 10M extension")
    print("Verified 10M extension", flush=True)
    return root
