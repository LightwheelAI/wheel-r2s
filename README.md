# Isaac Lab Wheel-Bolt Tighten · Real-to-Sim Recovery

Recover a local repair-bay simulation from six real RGB views and camera calibration. A G1 with Sharpa hands picks up the wrench, aligns it with the first wheel bolt, turns the bolt and withdraws. The reference scene, reset and recorded controls are included. Work receives the capture and fixed robot runtime. The proposed candidate delivers reconstructed scene USD assets and a retargeted command sequence. Judge measures the interaction produced by Newton.

| Review area | Files |
| --- | --- |
| Input and candidate | [Capture and delivery](data/README.md) · [Candidate contract](docs/task.md) |
| Baseline | [Original controls and reset](examples/baseline) · [Baseline manifest](examples/baseline/source.json) |
| Run and score | [Installation](docs/INSTALL.md) · [Replay](src/wheel_r2s/replay.py) · [Scorer](src/wheel_r2s/score.py) |
| Baseline evidence | [Local score and validation](validation/baseline.json) |

## Reference solution and local replay

Use the pinned Isaac Sim, Isaac Lab and Newton stack on Linux with one compatible NVIDIA GPU. The required wheel runtime, controller and assets live in this checkout. [Installation](docs/INSTALL.md)

```bash
python scripts/materialize_baseline.py runs/full-asset-baseline
python -m wheel_r2s.replay --asset-bundle --candidate runs/full-asset-baseline \
  --steps 5 --output runs/full-asset-baseline-smoke
python -m wheel_r2s.evaluate --check-only
python -m wheel_r2s.replay --steps 5 --output runs/smoke
python -m wheel_r2s.evaluate --reference "$JUDGE_REFERENCE" --output runs/baseline
```

The full-asset smoke command loads the exported candidate bundle from its manifest and checks reset, control stepping and state capture. The local evaluation command runs the restricted USD-layer prototype with the source scene and all 6,731 controls. Formal full-scene scoring and semantic validation remain task-construction work. The local development baseline is **61.08/100**. [Replay and score details](docs/task.md)

## Attribution

Homie / DecoupledWBC retains NVIDIA's Apache-2.0 attribution. Scene, robot and model assets retain their source terms. [Code license](LICENSE) · [Asset manifest](assets/manifest.json)
