"""Finalize and package the design-figure revision inside Docker."""
from pathlib import Path
import os
import shutil
import subprocess
assert Path('/.dockerenv').exists(), 'Run inside Docker'
root = Path('/workspace')
archive = root / 'reports/kda_system/amx_kda_icml_artifact.tar.gz'
prior = archive.with_name('amx_kda_icml_artifact.pre_design_figure.tar.gz')
if archive.exists() and not prior.exists():
    shutil.copy2(archive, prior)
p = root / 'research/kda_system/ARTIFACT_README.md'
text = p.read_text()
if '## GPU / AMX design figure' not in text:
    text += '''
## GPU / AMX design figure

The kernel design figure aligns the outgoing state equation with a source-informed GPU tile mapping and the implemented AMX direct path. Regenerate inside Docker with `python research/kda_system/design_comparison_figure.py`; the normal manuscript renderer also runs it. Vector PDF/SVG assets are in `paper/generated/kernel_design_comparison.*`, with a PNG and source/hash receipt in `reports/kda_system/design_comparison/`. The GPU panel is structural and untimed. Removed full FP32 copies and the state transpose pair are relative to the materialized CPU control; local temporaries and common scratch remain.
'''
    p.write_text(text)
env = os.environ.copy()
env['LD_PRELOAD'] = ''
subprocess.run(['python', 'research/kda_system/finalize_mechanism_models.py'],
               cwd=root, env=env, check=True)
