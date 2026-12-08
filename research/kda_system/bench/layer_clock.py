"""Benchmark-only exclusion of complete cache preparation from a layer clock."""
import time

class CacheExclusion:
    """Keep hook semantics; time the whole hook only inside the measured layer."""
    def __init__(self, hook, layer_context, clock=time.perf_counter_ns):
        self.hook = hook
        self.layer_context = layer_context
        self.clock = clock

    def __getattr__(self, name):
        return getattr(self.hook, name)

    def __call__(self, *args, **kwargs):
        row = self.layer_context.get()
        if row is None:
            return self.hook(*args, **kwargs)
        started = self.clock()
        try:
            return self.hook(*args, **kwargs)
        finally:
            elapsed = self.clock() - started
            row["cache_excluded_ns"] += elapsed
            row["cache_excluded_calls"] += 1
