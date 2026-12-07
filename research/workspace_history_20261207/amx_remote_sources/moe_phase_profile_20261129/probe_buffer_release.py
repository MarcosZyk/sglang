"""Context check: cost of releasing a touched 61.5 MiB CPU temporary."""
import gc
import json
import time

import torch

SIZE = int(61.5 * 1024 * 1024)
torch.set_num_threads(64)
rows = []
for i in range(10):
    x = torch.empty(SIZE, dtype=torch.uint8)
    x.fill_(1)
    start = time.perf_counter_ns()
    del x
    rows.append((time.perf_counter_ns() - start) / 1e6)
print(json.dumps({"bytes": SIZE, "release_ms": rows, "median_last_8": sorted(rows[2:])[3:5]}))
