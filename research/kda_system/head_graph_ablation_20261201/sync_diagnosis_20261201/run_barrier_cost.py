"""Run the exact two-worker spin barrier without prep/consume work."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "research/kda_system"))
from balanced_affinity import cpus_for
cpus = cpus_for(64)
src = HERE / "barrier_cost.cpp"
binary = ROOT / ".cache/experiment_build/barrier_cost_20261201"
binary.parent.mkdir(parents=True, exist_ok=True)
subprocess.run(["g++", "-O3", "-std=c++20", "-march=native", "-fopenmp",
                str(src), "-o", str(binary)], check=True)
rounds = []
for rep in range(3):
    run = subprocess.run([str(binary), ",".join(map(str, cpus))],
                         check=True, capture_output=True, text=True)
    rounds.append(json.loads(run.stdout))
    print("BARRIER_COST", rep, rounds[-1], flush=True)
report = {
    "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
    "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
    "cpus": cpus,
    "rounds": rounds,
}
(HERE / "barrier_cost.json").write_text(json.dumps(report, indent=2) + "\n")
