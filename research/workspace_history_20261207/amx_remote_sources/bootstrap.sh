#!/usr/bin/env bash
# Execute as root inside the pinned Xeon Docker image, with a work copy at /workspace.
set -euo pipefail
test -f /.dockerenv
cd /workspace
mkdir -p reports/kda_system .cache/research_py
apt-get -o Acquire::Retries=4 update > reports/kda_system/bootstrap_apt_update.log 2>&1
DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=4 install -y --no-install-recommends \
  g++ binutils ninja-build poppler-utils latexmk texlive-latex-extra texlive-fonts-recommended \
  > reports/kda_system/bootstrap_apt_install.log 2>&1
# The official wheel endpoint stalled during artifact checking on this server.
# Use an explicit mirror, bounded attempts and the official index as fallback.
kda_plot_ready=0
for kda_plot_index in https://mirrors.aliyun.com/pypi/simple/ https://pypi.org/simple/; do
  printf 'Index: %s\n' "$kda_plot_index" >> reports/kda_system/bootstrap_python.log
  if timeout 180s env UV_HTTP_RETRIES=4 UV_HTTP_TIMEOUT=30 uv pip install \
    --python python --target /workspace/.cache/research_py --index-url "$kda_plot_index" \
    'matplotlib==3.10.7' 'contourpy==1.3.3' 'cycler==0.12.1' \
    'fonttools==4.60.1' 'kiwisolver==1.4.9' 'pyparsing==3.2.5' \
    'numpy==2.3.5' 'Pillow==11.3.0' \
    >> reports/kda_system/bootstrap_python.log 2>&1; then
    printf '%s\n' "$kda_plot_index" > reports/kda_system/bootstrap_python_index.txt
    kda_plot_ready=1
    break
  fi
done
test "$kda_plot_ready" = 1
python - <<'PY'
import importlib.metadata as m
import json
from pathlib import Path
expected = {'torch':'2.14.0+cpu', 'transformers':'5.19.0', 'numpy':'2.3.5',
            'Pillow':'11.3.0', 'safetensors':'0.8.0', 'sglang-cpu':'0.5.22'}
actual = {name:m.version(name) for name in expected}
Path('reports/kda_system/bootstrap_stack.json').write_text(json.dumps({'expected':expected,'actual':actual}, indent=2)+'\n')
assert actual == expected, 'Pinned image package mismatch; inspect bootstrap_stack.json'
print('Pinned stack verified')
PY
