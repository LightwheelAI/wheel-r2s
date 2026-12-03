"""Load the manifest of a trusted full-scene bundle for local smoke tests."""

import json
from pathlib import Path

import numpy as np

from .submission import load_controls

SCHEMA = "wheel-r2s.asset-bundle.v1"
ASSET_KEYS = ("background", "tool", "fastener")


def load_bundle(candidate):
    candidate = candidate.resolve()
    manifest = candidate / "manifest.json"
    if manifest.is_symlink() or not manifest.is_file() or manifest.stat().st_size > 8192:
        raise ValueError("Expected a small manifest.json in the bundle root")
    data = json.loads(manifest.read_text())
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError(f"Expected schema {SCHEMA}")
    if data.get("meters_per_unit") != 1 or data.get("up_axis") != "Z":
        raise ValueError("Full-scene bundle must use metres and Z-up")
    scene = candidate / "scene"
    if scene.is_symlink() or not scene.is_dir():
        raise ValueError("Expected the bundle scene/ directory")

    assets = {}
    for key in ASSET_KEYS:
        value = data.get(key)
        path = Path(value) if isinstance(value, str) else Path()
        if path.is_absolute() or path.parts[:1] != ("scene",) or ".." in path.parts:
            raise ValueError(f"{key} must be a relative path under scene/")
        asset = candidate / path
        if (asset.suffix not in {".usd", ".usda", ".usdc"} or not asset.is_file()
                or not asset.resolve().is_relative_to(scene)):
            raise ValueError(f"Missing or unsupported USD for {key}: {path}")
        assets[key] = asset.resolve()

    poses = {}
    for key in ("tool", "fastener"):
        value = data.get(f"{key}_initial_pose_xyzw")
        if (not isinstance(value, list) or len(value) != 7
                or any(type(component) not in (int, float) for component in value)):
            raise ValueError(f"Expected XYZ and XYZW pose for {key}")
        pose = np.asarray(value, dtype=float)
        if not np.isfinite(pose).all() or not np.isclose(np.linalg.norm(pose[3:]), 1, atol=1e-5):
            raise ValueError(f"Expected a finite pose and unit quaternion for {key}")
        poses[key] = pose.tolist()

    return assets, poses, load_controls(candidate / "controls.npy")
