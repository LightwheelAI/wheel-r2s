"""Export the official scene and trajectory using the proposed full-asset interface."""

import argparse
import json
from pathlib import Path
import shutil

import h5py

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "examples" / "baseline"
ASSETS = ROOT / "assets"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    scene = output / "scene"
    scene.mkdir()
    # Preserve the source USD relative dependencies.
    shutil.copytree(ASSETS / "ZAI_example002", scene / "ZAI_example002")
    shutil.copytree(ASSETS / "ZAIWheelLug", scene / "ZAIWheelLug",
                    ignore=shutil.ignore_patterns("replay_render.json"))
    shutil.copy2(BASELINE / "controls.npy", output / "controls.npy")
    with h5py.File(BASELINE / "reset.h5") as reset:
        rigid = reset["initial_state/rigid_object"]
        tool_pose = rigid["tool/root_pose"][()].reshape(-1, 7)[0].tolist()
        screw_pose = rigid["screw/root_pose"][()].reshape(-1, 7)[0].tolist()
    (output / "manifest.json").write_text(json.dumps({
        "schema": "wheel-r2s.asset-bundle.v1",
        "meters_per_unit": 1,
        "up_axis": "Z",
        "background": "scene/ZAIWheelLug/background.usd",
        "tool": "scene/ZAIWheelLug/tool.usd",
        "fastener": "scene/ZAIWheelLug/screw.usd",
        "tool_initial_pose_xyzw": tool_pose,
        "fastener_initial_pose_xyzw": screw_pose,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
