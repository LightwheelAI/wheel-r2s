# Capture and Judge delivery

The local package was prepared from a single technician demonstration. It contains the first fastener interaction, from reaching for the wrench through the first socket withdrawal, at 1920×1080 and 30 fps. Each view has 205 decoded frames. The six exports were verified against the original decoded frames by pixel checksums.

| Package directory | Contents and consumer |
| --- | --- |
| `capture/` | Work and reviewer input. `manifest.json`, six MP4 files and six matching camera JSON files. View names are `left_frontview`, `right_frontview`, `left_downview`, `right_downview`, `left_sideview`, `right_sideview`. |
| `judge/` | Review or Judge input. `reference.json` contains the frozen observations, registration, event rules and score scales. Keep it outside the Agent workspace and expose only aggregate results during a research run. |

## Work capture

Download `wheel-r2s-capture-v2.zip` (652,482,314 bytes) from the versioned release. The archive SHA-256 is `d43b7d74391b88ed14434d19398f41e1f01e715897c505a8a49f6ebabcd9de3f`. The [capture manifest](capture_manifest.json) lists SHA-256 for all 12 inputs. Verify the archive and stage its `capture/` directory with the fixed robot/runtime SDK before launching offline Work. [Download capture](https://github.com/LightwheelAI/wheel-r2s/releases/download/capture-v2/wheel-r2s-capture-v2.zip) · [Release and checksum](https://github.com/LightwheelAI/wheel-r2s/releases/tag/capture-v2)

The official scene and recorded controls are reference-solution artifacts. Work produces its own USD bundle and controls.

Clip frame zero is source decoded frame 13908. Source frames 13908 through 14112 are included. Camera records preserve their one-based source tags, so `frames[i].frame == 13909 + i`. Each camera JSON carries the undistorted intrinsics and per-frame `R_w2c` and `t_w2c`. Projection follows `X_camera = R_w2c X_world + t_w2c`. The capture package contains the six recorded head-rig views of one interaction at one physical workstation.

## Judge reference

`wheel-r2s-judge-v2.zip` is supplied separately to authorized reviewers and task builders. Request GitHub access from the proposal contact. The builder stages `judge/reference.json` in the task's hidden `tests/`. The archive also includes baseline replay evidence for reviewers. Judge returns aggregate geometry, trajectory and completion scores to Work. [Judge release, access required](https://github.com/LightwheelAI/wheel-r2s-judge/releases/tag/judge-v2)
