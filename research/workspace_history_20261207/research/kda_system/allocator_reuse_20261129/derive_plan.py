"""Create a fixed startup pool plan from the exploratory A3B sweep."""
import hashlib
import json
import sys
from pathlib import Path

trace = Path(sys.argv[1])
out = Path(sys.argv[2])
rows = [json.loads(s) for s in trace.read_text().splitlines() if s]
assert rows and all(x['pool_after']['max_cached_bytes'] == 2 << 30 for x in rows)
assert any(x['control']['length'] == 4096 for x in rows)
peak = rows[-1]['pool_after']['peak_live_by_capacity']
startup = [[int(size), int(count)] for size,count in peak.items() if count]
startup.sort()
bytes_total = sum(size*count for size,count in startup)
assert bytes_total < 2 << 30
plan = {
    'model': 'Kimi-Linear-48B-A3B-Instruct',
    'max_prefill_tokens': 4096,
    'source_trace_sha256': hashlib.sha256(trace.read_bytes()).hexdigest(),
    'startup': startup,
    'by_length': {},
    'reserved_bytes': bytes_total,
}
out.write_text(json.dumps(plan, indent=2) + '\n')
print('PLAN', out, 'classes', len(startup), 'reserved_mib', round(bytes_total/1048576,2))
