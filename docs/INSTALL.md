# Installation

Use Linux x86-64, Python 3.12 and a CUDA-compatible NVIDIA GPU supported by Isaac Sim. The pinned profile is Isaac Sim 6.0.1.0, Isaac Lab 3.0.0b2, Newton 1.4.0, Warp 1.17.0 and PyTorch 2.10.0+cu128. [Dependency pins](../requirements/sim-distributions.txt) · [Installer](../scripts/install_sim.sh)

```bash
git lfs install --local
git lfs pull
python3.12 -m venv .venv
source .venv/bin/activate
# After reviewing the NVIDIA Omniverse license
export ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES
bash scripts/install_sim.sh
python -m wheel_r2s.replay --steps 5 --output runs/smoke
```

Install and launch from the standalone checkout. The installer verifies package versions, materialized asset hashes and a CUDA operation. The first simulator launch can take several minutes for USD collision conversion and kernel setup. Replay runs headless with the reference collision capacity and state-only observations. Work can read the capture with the pinned ImageIO and FFmpeg backend and perform geometry fitting with NumPy/SciPy. [Preflight](../scripts/preflight.py) · [Local verification](../validation/baseline.json)
