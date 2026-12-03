# Evaluation contract

## Work input and official candidate

Following the source-video reconstruction task format, Work receives the six-view [capture package](../data/README.md), camera calibration, a pinned simulation environment and the fixed G1/Sharpa robot and Homie controller SDK. Work derives the repair-bay scene and robot trajectory from the recordings. The original workshop assets, reset and recorded controls are kept as the official reference solution for Solution and Judge.

The proposed candidate directory contains these assets.

```text
WORKDIR/
├── manifest.json       # Asset paths, SI units and initial object poses
├── scene/
│   ├── background.usd  # Reconstructed workstation and installed wheel
│   ├── tool.usd        # Dynamic wrench, socket and physical properties
│   ├── screw.usd       # Target fastener and its collision geometry
│   └── resources/      # Relative USD, mesh and texture dependencies, as needed
└── controls.npy        # Robot command sequence at 50 Hz
```

The manifest uses schema `wheel-r2s.asset-bundle.v1`, `meters_per_unit: 1`, `up_axis: "Z"`, three relative USD paths named `background`, `tool` and `fastener`, and initial poses `tool_initial_pose_xyzw` and `fastener_initial_pose_xyzw` (XYZ metres followed by XYZW quaternion). Paths may be nested within `scene/` as long as dependencies remain in the bundle. The robot and controller are supplied by the SDK. The wheel and fixed supports are static. The mechanism must preserve the one-fastener interaction and fixed screw/thread physics. Tool USD provides the same socket, shoulder and grip semantic features used by the scorer. `controls.npy` is finite float32, shape `(6731, 65)`, in the fixed [action order and units](../configs/g1_sharpa_contract.json). The seven base/torso commands precede 58 upper-body targets.

Work generates the USD assets and command sequence offline, using image-based geometry, tracking, IK and physical refinement. Judge imports the submitted assets, places the fixed robot, performs the reset and replays the commands. It measures the actual tool dimensions and executed motion. Judge owns the camera registration, control interface, physics solver, mechanism and scoring. The final task adapter must check the scene's semantic parts, preserve the task's fixed mechanics and stage only local, self-contained USD dependencies before import.

## Reference solution and local development implementation

Materialize the official full-asset candidate without training:

```bash
python scripts/materialize_baseline.py runs/full-asset-baseline
python -m wheel_r2s.replay --asset-bundle --candidate runs/full-asset-baseline \
  --steps 5 --output runs/full-asset-baseline-smoke
```

The materializer produces the same manifest, scene asset bundle and command-array layout proposed for Agent submissions. The smoke command loads the three USDs from that bundle, applies the tool and fastener poses from the manifest and executes the first five controls while recording state. Use this command with trusted assets. The source reset supplies the fixed robot state and velocities. [Source identity](../examples/baseline/source.json)

The local full-length evaluator uses a restricted calibration layer over the source workshop and mechanism. It accepts `scene.usda` and `controls.npy`, applies the tool scale, mass, friction and starting offset to the source asset, and runs Newton. Candidate semantic validation and formal full-scene scoring are task-construction work. The existing 61.08 score is based on the original scene and controls, with the same motion reference and scoring formula below. [Layer example](../examples/scene-format.usda)

```bash
python -m wheel_r2s.evaluate --check-only
python -m wheel_r2s.replay --steps 5 --output runs/smoke
python -m wheel_r2s.evaluate --reference "$JUDGE_REFERENCE" --output runs/baseline
```

The layer prototype accepts uniform tool scale [0.8, 1.6], mass [0.225, 0.90] kg, static grip friction [0.5, 1.5] with dynamic friction at 0.8 times that value, and XYZ offsets bounded by ±0.15 m XY and ±0.025 m Z. Judge generates the effective USD for that local trial. Both original and modified calibration trials have been tested on GPU.

## Judge protocol

Stage the declared candidate asset bundle and controls read-only and keep the reference and output outside Work. Judge returns aggregate scores and stage totals. The benchmark deployment must enforce these file and feedback boundaries.

Each candidate gets one 6,731-step replay of the fixed first-fastener interaction (134.62 simulated seconds). One initialization warm-up step precedes graph capture and a full reset; only the subsequent 6,731 controls contribute to the score. No candidate-driven reset, state injection, resampling or additional attempts. An infrastructure failure can be retried with identical inputs as a new attempt. Invalid artifacts, replay failure, nonfinite or incomplete states, evaluator failure and timeouts are unscored. A full physical replay that fails to reach a motion stage receives zero for the affected trajectory component. The 90-minute local replay timeout includes startup.

## Score out of 100

| Component | Score |
| --- | --- |
| Geometry · 40 | The two frozen tool dimensions are socket mouth to shoulder and socket mouth to grip join. Each gets `20 × max(0, 1 − abs(sim − real) / real)`. The wheel pitch-circle dimension is outside the scored workload because equivalent physical hole centers remain unverified. |
| Executed trajectory · 40 | Four stages of 10 points each, with position and axis direction worth 5 each. The 17 annotated timestamps are aligned within stages using the common camera registration and fixed state-derived anchors. Score proportion is `max(0, 1 − error / scale)`. The scales are 100 mm, 108 px or 90°. Use validated 3D position or direction where included, otherwise use marked 2D observations. Average available views, then the frozen frame observations for each component. The same observation is counted once. |
| Physical completion · 20 | Pick up and carry 5, functional engagement 5, turn 8, withdrawal 2. Functional engagement uses a sustained gap within 6 mm together with tightening-direction screw motion and pitch consistency. Turning requires 25–35 degrees with the specified lateral, tilt and pitch checks. Final axial clearance must exceed 40 mm for the withdrawal award. |

The four time intervals are bounded by the first sustained tool displacement over 10 mm, lift over 80 mm, socket-target gap at most 8 mm, and axial withdrawal at least 20 mm and 40 mm. Each threshold must hold for ten control steps. These alignment events are independent of the physical completion score. The engagement proxy requires a sustained gap within 6 mm and at least 5° of screw rotation in the tightening direction with pitch residual below 0.1 mm. The tightening check also requires lateral displacement below 0.5 mm and axis tilt below 3°. Pickup and carry requires lift above 80 mm, robot carrying displacement above 150 mm and grasp-point drift below 20 mm.

For one capture, repeated aggregate feedback can favor that interaction. The score supports reconstruction for that clip and workstation. The real labels do not provide independent torque or preload measurements. [Aggregate validation](../validation/baseline.json)
