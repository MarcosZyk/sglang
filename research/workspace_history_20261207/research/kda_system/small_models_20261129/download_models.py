"""Pinned, resumable, hash-verified downloads for the two small KDA models."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
REPORT = ROOT / "reports/kda_system/small_models_20261129"
ENDPOINT = "https://hf-mirror.com"
MODELS = (
    ("k3_small", "inference-optimization/Kimi-K3-4.6B-A4.5B-small",
     ROOT / "models/Kimi-K3-4.6B-A4.5B-small"),
    ("ling_tiny_fp8", "inclusionAI/Ling-3.0-tiny-fp8",
     ROOT / "models/Ling-3.0-tiny-fp8"),
)


def digest(path: Path, name: str):
    h = hashlib.new(name)
    if name == "sha1":
        h.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verified(path: Path, item: dict):
    if not path.exists() or path.stat().st_size != item["size"]:
        return False
    lfs_sha = (item.get("lfs") or {}).get("sha256")
    if lfs_sha:
        return digest(path, "sha256") == lfs_sha
    return digest(path, "sha1") == item["blobId"]


def fetch(repo: str, revision: str, output: Path, item: dict):
    name = item["rfilename"]
    final = output / name
    final.parent.mkdir(parents=True, exist_ok=True)
    partial = final.with_suffix(final.suffix + ".partial")
    if verified(final, item):
        return name, dict(size=item["size"], sha256=digest(final, "sha256"), reused=True)
    for attempt in range(8):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            if offset == item["size"] and verified(partial, item):
                partial.replace(final)
                break
            if offset >= item["size"]:
                raise RuntimeError(f"Invalid partial size for {name}: {offset}")
            url = f"{ENDPOINT}/{repo}/resolve/{revision}/{name}?download=true"
            headers = {"User-Agent": "amx-kda-research/1.0"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=90) as response:
                if offset:
                    cr = response.headers.get("Content-Range", "")
                    if response.status != 206 or not cr.startswith(f"bytes {offset}-"):
                        raise RuntimeError(f"Resume range rejected for {name}: {response.status} {cr}")
                start = time.monotonic()
                last = start
                begin = offset
                with partial.open("ab" if offset else "wb") as stream:
                    for chunk in iter(lambda: response.read(8 * 1024 * 1024), b""):
                        stream.write(chunk)
                        offset += len(chunk)
                        now = time.monotonic()
                        if now - last >= 20:
                            print("PROGRESS", name, offset, item["size"],
                                  round((offset - begin) / max(now - start, 0.001) / 1e6, 1),
                                  flush=True)
                            last = now
            if not verified(partial, item):
                raise RuntimeError(f"Size/hash mismatch for {name}: {partial.stat().st_size}")
            partial.replace(final)
            break
        except Exception as error:
            print("RETRY", repo, name, attempt + 1, repr(error), flush=True)
            if attempt == 7:
                raise
            time.sleep(min(attempt + 1, 5))
    print("VERIFIED", repo, name, item["size"], flush=True)
    return name, dict(size=item["size"], sha256=digest(final, "sha256"), reused=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--model", choices=[label for label, _, _ in MODELS])
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        raise ValueError("workers must be 1..8")
    REPORT.mkdir(parents=True, exist_ok=True)
    for label, expected_repo, output in MODELS:
        if args.model is not None and label != args.model:
            continue
        metadata = json.loads((REPORT / f"{label}_metadata.json").read_text())
        repo = metadata["id"]
        revision = metadata["sha"]
        assert repo == expected_repo and len(revision) == 40
        entries = metadata["siblings"]
        small = [x for x in entries if not x["rfilename"].endswith(".safetensors")]
        weights = [x for x in entries if x["rfilename"].endswith(".safetensors")]
        output.mkdir(parents=True, exist_ok=True)
        records = dict(fetch(repo, revision, output, item) for item in small)
        if not args.metadata_only:
            needed = sum(x["size"] for x in weights
                         if not verified(output / x["rfilename"], x))
            stat = os.statvfs(output)
            available = stat.f_bavail * stat.f_frsize
            if available < needed + 20 * 1024**3:
                raise RuntimeError(f"Insufficient disk space for {repo}: {available} < {needed}")
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for name, record in pool.map(
                    lambda item: fetch(repo, revision, output, item), weights
                ):
                    records[name] = record
        complete = len(records) == len(entries)
        receipt = dict(
            complete=complete, repo=repo, revision=revision,
            metadata_endpoint=ENDPOINT, output=str(output), files=records,
            weights_receipt=str(output / "weights_receipt.json") if (output / "weights_receipt.json").exists() else None,
            weight_bytes=sum(x["size"] for x in weights),
            completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            script_sha256=digest(Path(__file__), "sha256"),
        )
        target = output / ("source.json" if complete else "metadata_receipt.json")
        target.write_text(json.dumps(receipt, indent=2) + "\n")
        print("MODEL_COMPLETE" if complete else "METADATA_COMPLETE",
              repo, revision, len(records), flush=True)


if __name__ == "__main__":
    main()
