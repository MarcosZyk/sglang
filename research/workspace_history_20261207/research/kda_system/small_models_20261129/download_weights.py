"""Download weight files while metadata files are fetched in parallel."""
from concurrent.futures import ThreadPoolExecutor
import datetime
import json
import os
from pathlib import Path
from download_models import MODELS, REPORT, fetch, verified, digest

assert Path("/.dockerenv").exists()
for label, repo, output in MODELS:
    meta = json.loads((REPORT / f"{label}_metadata.json").read_text())
    assert meta["id"] == repo
    revision = meta["sha"]
    weights = [x for x in meta["siblings"] if x["rfilename"].endswith(".safetensors")]
    output.mkdir(parents=True, exist_ok=True)
    needed = sum(x["size"] for x in weights
                 if not verified(output / x["rfilename"], x))
    st = os.statvfs(output)
    available = st.f_bavail * st.f_frsize
    assert available > needed + 20 * 1024**3, (available, needed)
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = dict(pool.map(lambda item: fetch(repo, revision, output, item), weights))
    receipt = {
        "repo": repo, "revision": revision, "endpoint": "https://hf-mirror.com",
        "complete_weights": len(records) == len(weights),
        "weight_bytes": sum(x["size"] for x in weights),
        "files": records,
        "completed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "script_sha256": digest(Path(__file__), "sha256"),
    }
    (output / "weights_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("WEIGHTS_COMPLETE", repo, revision, receipt["weight_bytes"], flush=True)
