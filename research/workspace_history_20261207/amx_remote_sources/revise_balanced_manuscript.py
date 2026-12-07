"""Render the canonical manuscript and evidence-derived evaluation fragments."""
from pathlib import Path
import os, subprocess
assert Path('/.dockerenv').exists()
root=Path('/workspace')
env=os.environ.copy();env['LD_PRELOAD']=''
subprocess.run(['python','research/kda_system/system_evaluation.py'],cwd=root,env=env,check=True)
subprocess.run(['python','research/kda_system/design_comparison_figure.py'],cwd=root,env=env,check=True)
subprocess.run(['python','research/kda_system/background_architecture_figure.py'],cwd=root,env=env,check=True)
subprocess.run(['python','research/kda_system/optimality_figures.py'],cwd=root,env=env,check=True)
subprocess.run(['python','research/kda_system/compact_evaluation_figures.py'],cwd=root,env=env,check=True)
source=root/'paper/main.source.tex'
assert source.exists(), 'Canonical manuscript source is required; do not regenerate from historical drafts'
(root/'paper/main.tex').write_text(source.read_text())
print('SYSTEM-STYLE MANUSCRIPT RENDERED FROM main.source.tex',flush=True)
