#!/usr/bin/env bash
# Run inside a new Python 3.12 virtual environment on Linux x86_64.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python -c 'import sys; assert sys.version_info[:2] == (3, 12), "Python 3.12 required"; assert sys.prefix != sys.base_prefix, "Activate an isolated virtual environment first"'
python -c 'import importlib.util; assert importlib.util.find_spec("gr00t") is None, "Use a separate simulation venv, not the GR00T venv"'
python -m pip install --no-compile -c requirements/sim-constraints.txt 'torch==2.10.0+cu128' 'torchvision==0.25.0+cu128' --index-url https://download.pytorch.org/whl/cu128
python -m pip install --no-compile --no-deps --extra-index-url https://pypi.nvidia.com -r requirements/sim-distributions.txt
python -m pip install --no-compile --no-deps --extra-index-url https://pypi.nvidia.com -r requirements/sim-gui.txt
python -m pip install --no-compile -c requirements/sim-constraints.txt -r requirements/sim-python.txt
python -m pip install --no-compile --no-deps -e .
python scripts/preflight.py
