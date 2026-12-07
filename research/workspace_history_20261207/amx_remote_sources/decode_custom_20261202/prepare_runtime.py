"""Derive serving instrumentation from the frozen prefill study; Docker only."""
from pathlib import Path
import py_compile
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
source=(ROOT/"research/kda_system/three_step_ablation_20261202/runtime_study.py").read_text()
source=source.replace('VARIANTS = {"G":0,"S1":1,"S2":2,"S3":3}',
 'VARIANTS = {"Legacy":1,"Base":1,"Row1":1,"Alg2":1,"FuseRow1":1,"FuseAlg2":1}')
begin=source.index("    base.variant = ");end=source.index("    torch.ops.kda_graph_ab_v2.forward = operator",begin)
source=source[:begin]+'''    import decode_route
    base.variant = lambda: 1
    legacy_forward = torch.ops.kda_graph_ab_v2.forward
    prefill_forward = graph.forward

    def operator(*args, **kwargs):
        if kwargs or len(args)!=20:
            raise RuntimeError("Expected 20 positional graph arguments")
        record = _CURRENT.get()
        control = _control()
        name = control["variant"]
        values = list(args)
        decode = bool(values[-3])
        detail = bool(record and record["detail"])
        started = time.perf_counter_ns()
        if not decode:
            values[-2] = 3
            values[-1] = record is not None
            output, times = prefill_forward(*values)
        elif name=="Legacy":
            values[-2] = 1
            values[-1] = detail
            output, times = legacy_forward(*values)
        else:
            output, native_times = decode_route.forward(values,name,detail)
            times = None
            if native_times is not None:
                prepare=(time.perf_counter_ns()-started)/1e6-float(native_times[3])
                # Stage2 includes normalization and gate. Not recurrence-only.
                times=torch.tensor([max(0.,prepare),float(native_times[0]),0.,
                                    float(native_times[1]),float(native_times[2])])
        elapsed = (time.perf_counter_ns()-started)/1e6
        if record is not None:
            record["operator_wall_ms"] += elapsed
            record["operator_calls"] += 1
            record["decode_workspace_counters"] = dict(decode_route.COUNTERS)
            record["decode_timing_boundary"] = ("complete_operator_only" if decode and not detail
                else "staged_operator_diagnostic" if decode else "prefill_recurrence")
            if times is not None:
                for name,value in zip(PHASES,times.tolist()):
                    record["operator_phase_ms"][name] += float(value)
        return output, times

'''+source[end:]
(HERE/"runtime_study.py").write_text(source)
plugin=(ROOT/"research/kda_system/three_step_ablation_20261202/plugin/sitecustomize.py").read_text().replace("three_step_ablation_20261202","decode_custom_20261202")
(HERE/"plugin").mkdir(exist_ok=True);(HERE/"plugin/sitecustomize.py").write_text(plugin)
for p in (HERE/"runtime_study.py",HERE/"plugin/sitecustomize.py",HERE/"decode_route.py"):
 py_compile.compile(str(p),doraise=True)
print("RUNTIME_READY",flush=True)
