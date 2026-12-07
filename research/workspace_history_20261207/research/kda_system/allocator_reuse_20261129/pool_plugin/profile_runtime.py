"""Selected-layer scale profile plus bounded pool lifecycle and evidence."""
import functools
import importlib.util
import json
import os
from pathlib import Path
import resource
import time

from pool_runtime import POOL

BASE = Path('/workspace/research/kda_system/a3b_length_sweep_20261129/scale_audit_plugin/profile_runtime.py')
_spec = importlib.util.spec_from_file_location('_allocator_scale_profile', BASE)
_parent = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_parent)
TRACE = Path(os.environ['AMX_POOL_TRACE'])
CONTROL = Path(os.environ['AMX_LAYER_PROFILE_CONTROL'])
PLAN = Path(os.environ['AMX_POOL_PLAN_FILE'])
_planned = set()

def _rss_kib():
    with open('/proc/self/status') as stream:
        for line in stream:
            if line.startswith('VmRSS:'):
                return int(line.split()[1])
    raise RuntimeError('VmRSS unavailable')

def install():
    assert POOL is not None
    _parent.install()
    from sglang.srt.models import kimi_linear as model
    original_init = model.KimiLinearForCausalLM.__init__

    @functools.wraps(original_init)
    def init(self, config, *args, **kwargs):
        original_init(self, config, *args, **kwargs)
        plan = json.loads(PLAN.read_text())
        assert plan['model'] == 'Kimi-Linear-48B-A3B-Instruct'
        assert int(config.hidden_size) == 2304 and int(config.num_hidden_layers) == 27
        assert int(config.n_routed_experts) == 256
        started = time.perf_counter_ns()
        added = 0
        for size, count in plan['startup']:
            added += POOL.reserve(int(size), int(count))
        self._amx_pool_startup_bytes = added
        self._amx_pool_startup_ms = (time.perf_counter_ns() - started) / 1e6
        assert POOL.stats()['cached_bytes'] >= plan['reserved_bytes']
        print(f'A3B CPU pool reserved {added/1048576:.1f} MiB before weight load', flush=True)

    model.KimiLinearForCausalLM.__init__ = init
    original = model.KimiLinearForCausalLM.forward

    @functools.wraps(original)
    def forward(self, input_ids, positions, forward_batch, *args, **kwargs):
        mode = forward_batch.forward_mode.name
        if mode != 'EXTEND':
            return original(self, input_ids, positions, forward_batch, *args, **kwargs)
        length = int(input_ids.numel())
        plan = json.loads(PLAN.read_text())
        assert length <= plan['max_prefill_tokens']
        reservation_bytes = 0
        pre_started = time.perf_counter_ns()
        if length not in _planned:
            for size, count in plan['by_length'].get(str(length), []):
                reservation_bytes += POOL.reserve(int(size), int(count))
            _planned.add(length)
        reserve_ms = (time.perf_counter_ns() - pre_started) / 1e6
        before = POOL.stats()
        faults_before = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
        rss_before = _rss_kib()
        started = time.perf_counter_ns()
        POOL.activate()
        try:
            result = original(self, input_ids, positions, forward_batch, *args, **kwargs)
        finally:
            POOL.deactivate()
            after = POOL.stats()
            record = {
                'control': json.loads(CONTROL.read_text()),
                'mode': mode, 'tokens': length,
                'startup_reservation_bytes': self._amx_pool_startup_bytes,
                'startup_reservation_ms': self._amx_pool_startup_ms,
                'plan_reservation_bytes': reservation_bytes,
                'plan_reservation_ms': reserve_ms,
                'forward_ms': (time.perf_counter_ns() - started) / 1e6,
                'forward_minflt': resource.getrusage(resource.RUSAGE_SELF).ru_minflt - faults_before,
                'rss_before_kib': rss_before, 'rss_after_kib': _rss_kib(),
                'pool_before': before, 'pool_after': after,
            }
            with TRACE.open('a') as stream:
                stream.write(json.dumps(record, separators=(',', ':')) + '\n')
        return result

    model.KimiLinearForCausalLM.forward = forward
    print('A3B bounded CPU activation pool profile installed', flush=True)
