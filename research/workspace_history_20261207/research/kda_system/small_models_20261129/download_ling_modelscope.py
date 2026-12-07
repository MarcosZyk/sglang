"""Fetch the official Ling FP8 weights from ModelScope, verify HF-published SHA256."""
from concurrent.futures import ThreadPoolExecutor
import datetime
import json
from pathlib import Path
import time
import urllib.request
from download_models import REPORT, digest, verified

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
MODEL = ROOT / "models/Ling-3.0-tiny-fp8"
meta = json.loads((REPORT / "ling_tiny_fp8_metadata.json").read_text())
assert meta["id"] == "inclusionAI/Ling-3.0-tiny-fp8"
weights = [x for x in meta["siblings"] if x["rfilename"].endswith(".safetensors")]
url_root = "https://modelscope.cn/models/inclusionAI/Ling-3.0-tiny-fp8/resolve/master"


def fetch(item):
    name = item["rfilename"]
    final = MODEL / name
    partial = MODEL / (name + ".ms.partial")
    if verified(final, item):
        print("REUSED", name, flush=True)
        return name, {"size": item["size"], "sha256": (item["lfs"] or {})["sha256"],
                      "reused": True}
    for attempt in range(6):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            if offset == item["size"] and verified(partial, item):
                partial.replace(final)
                break
            if offset >= item["size"]:
                raise RuntimeError(f"Bad partial size {name}: {offset}")
            request = urllib.request.Request(
                f"{url_root}/{name}",
                headers={"User-Agent": "AMX-KDA-research/1.0",
                         **({"Range": f"bytes={offset}-"} if offset else {})},
            )
            with urllib.request.urlopen(request, timeout=90) as response:
                if offset:
                    content_range = response.headers.get("Content-Range", "")
                    if response.status != 206 or not content_range.startswith(f"bytes {offset}-"):
                        raise RuntimeError(f"Range rejected: {response.status} {content_range}")
                start = time.monotonic()
                previous = start
                begin = offset
                with partial.open("ab" if offset else "wb") as stream:
                    while chunk := response.read(1024 * 1024):
                        stream.write(chunk)
                        offset += len(chunk)
                        now = time.monotonic()
                        if now - previous >= 10:
                            print("PROGRESS", name, offset, item["size"],
                                  round((offset - begin) / max(now - start, 0.001) / 1e6, 1),
                                  flush=True)
                            previous = now
            if not verified(partial, item):
                raise RuntimeError(f"Hash/size mismatch: {name}, got {partial.stat().st_size}")
            partial.replace(final)
            break
        except Exception as error:
            print("RETRY", name, attempt + 1, repr(error), flush=True)
            if attempt == 5:
                raise
            time.sleep(min(attempt + 1, 5))
    print("VERIFIED", name, item["size"], flush=True)
    return name, {"size": item["size"], "sha256": (item["lfs"] or {})["sha256"],
                  "reused": False}


with ThreadPoolExecutor(max_workers=8) as pool:
    records = dict(pool.map(fetch, weights))
assert len(records) == len(weights)
receipt = {
    "complete_weights": True, "repo": meta["id"],
    "huggingface_revision": meta["sha"], "download_endpoint": url_root,
    "weight_bytes": sum(x["size"] for x in weights),
    "files": records,
    "script_sha256": digest(Path(__file__), "sha256"),
    "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
}
(MODEL / "weights_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print("LING_MODELSCOPE_WEIGHTS_COMPLETE", receipt["weight_bytes"], flush=True)
