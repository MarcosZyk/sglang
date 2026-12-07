"""Run the published study in a fresh artifact copy mounted at /workspace.

Programs execute sequentially in Docker. Existing result paths are overwritten
for the selected phase, so keep the published archive and original workspace.
"""
from pathlib import Path
import argparse
import datetime
import json
import os
import subprocess

assert Path('/.dockerenv').exists(), 'Run inside Docker'
root = Path('/workspace')
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--phase', choices=['correctness', 'benchmarks', 'assets', 'tp', 'balanced', 'layers', 'followup', 'diagnosis', 'report', 'all'], default='report')
parser.add_argument('--list', action='store_true', help='Print commands without executing them')
args = parser.parse_args()
env = os.environ.copy()
env.pop('ONEDNN_MAX_CPU_ISA', None)
env.pop('DNNL_MAX_CPU_ISA', None)
env.update(SGLANG_USE_CPU_ENGINE='1', PYTHONUNBUFFERED='1', MAX_JOBS='2')
correctness = [
    ['python', 'research/build_kda_cpu_poc.py'],
    ['python', 'research/kda_system/build.py'],
    ['python', 'research/kda_system/validate.py'],
    ['python', 'research/kda_system/check_serving_semantics.py'],
]
benchmarks = [
    ['python', 'research/kda_system/download_selected_weights.py'],
    ['python', 'research/kda_system/freeze_and_run.py'],
    ['python', 'research/kda_system/queue_native.py'],
    ['python', 'research/kda_system/post_experiments.py'],
    ['python', 'research/kda_system/scaling_experiments.py'],
]
tp = [
    ['python', 'research/kda_system/tp_capture.py'],
    ['python', 'research/kda_system/tp_run.py', '--collect-source'],
    ['python', 'research/kda_system/tp_run.py'],
    ['python', 'research/kda_system/tp_summarize.py'],
]
assets = [['python', 'research/kda_system/download_selected_weights.py'], ['python', 'research/kda_system/prepare_native.py']]
balanced = [['python', 'research/kda_system/balanced_affinity.py'], ['python', 'research/kda_system/head_shape_run.py']]
layers = [['python', 'research/kda_system/download_layer0.py'], ['python', 'research/kda_system/complete_layer_capture.py'], ['python', 'research/kda_system/complete_layer_validate.py'], ['python', 'research/kda_system/complete_layer_run.py']]
followup = [['python', 'research/kda_system/prepare_positive_layer.py'], ['python', 'research/kda_system/positive_layer_capture.py'], ['python', 'research/kda_system/positive_layer_validate.py'], ['python', 'research/kda_system/positive_layer_run.py'], ['python', 'research/kda_system/complete_layer_profile.py', '--cores', '32'], ['python', 'research/kda_system/complete_layer_profile.py', '--cores', '96'], ['python', 'research/kda_system/c64_layer_pipeline.py']]
diagnosis = [['python', 'research/kda_system/scaling_diagnostic_run.py'], ['python', 'research/kda_system/scaling_diagnostic_summarize.py']]
if args.phase in ['balanced', 'layers', 'followup', 'diagnosis']:env['LD_PRELOAD']=''
if args.phase in ['benchmarks', 'assets', 'tp', 'all'] and not set(range(32,96)) <= os.sched_getaffinity(0):
    raise RuntimeError('Historical phases require a separate container with cpuset32-95. Use balanced/layers for the current cpuset8-39,48-79,88-119.')
report = [
    ['python', 'research/kda_system/scaling_diagnostic_summarize.py'],
    ['python', 'research/kda_system/summarize.py'],
    ['python', 'research/kda_system/tp_summarize.py'],
    ['python', 'research/kda_system/architecture_characterization.py'],
    ['python', 'research/kda_system/write_final_report.py'],
    ['python', 'research/kda_system/balanced_summarize.py'],
    ['python', 'research/kda_system/revise_balanced_manuscript.py'],
    ['python', 'research/kda_system/write_balanced_report.py'],
    ['latexmk', '-pdf', '-interaction=nonstopmode', '-halt-on-error', 'main.tex'],
    ['python', 'research/kda_system/presentation_audit.py'],
    ['python', 'research/kda_system/latency_audit.py'],
]
if args.phase == 'all' and not args.list:
    raise RuntimeError('Historical and balanced phases require different cpusets; run correctness/assets (or historical benchmarks/tp) in32-95, then balanced/layers/report in8-39,48-79,88-119. See BALANCED_DESIGN.md.')
commands = (correctness + benchmarks + tp + report + [['python', 'research/kda_system/final_audit.py']]
            if args.phase == 'all' else {'correctness': correctness, 'benchmarks': benchmarks, 'assets': assets, 'tp': tp, 'balanced': balanced, 'layers': layers, 'followup': followup, 'diagnosis': diagnosis, 'report': report}[args.phase])
if args.list:
    print(json.dumps(commands, indent=2))
    raise SystemExit(0)
manifest = {'phase': args.phase, 'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'complete': False, 'runs': []}
out = root / 'reports/kda_system'
out.mkdir(parents=True, exist_ok=True)
for index, command in enumerate(commands):
    is_tex = command[0] == 'latexmk'
    cwd = root / 'paper' if is_tex else root
    current_env = env.copy()
    if is_tex:
        current_env.update(TEXINPUTS='./style:', BIBINPUTS='./style:')
    print('RUN', ' '.join(command), flush=True)
    log = out / f'reproduction_{args.phase}_{index:02d}.log'
    with log.open('w') as f:
        code = subprocess.call(command, cwd=cwd, env=current_env, stdout=f, stderr=subprocess.STDOUT)
    manifest['runs'].append({'command': command, 'code': code, 'log': str(log.relative_to(root))})
    (out / f'reproduction_{args.phase}.json').write_text(json.dumps(manifest, indent=2) + '\n')
    if code:
        raise RuntimeError(f'Command failed; inspect {log}')
manifest['complete'] = True
(out / f'reproduction_{args.phase}.json').write_text(json.dumps(manifest, indent=2) + '\n')
print('REPRODUCTION PHASE PASSED', args.phase)
