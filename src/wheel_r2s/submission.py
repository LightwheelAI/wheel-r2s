"""Read the bounded scene layer and fixed-rate commands in a submission."""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "examples" / "baseline"
CONTROL_STEPS = 6731
CONTROL_WIDTH = 65
CONTROL_DT = 0.02
TOOL = "assets/ZAIWheelLug/tool.usd"
SCENE_LAYER = '''#usda 1.0
(
    customLayerData = {{
        string schema = "wheel-r2s.scene.v1"
    }}
    metersPerUnit = 1
    upAxis = "Z"
)

over "World"
{{
    over "Tool"
    {{
        float physics:mass = {mass}
        double3 xformOp:scale:calibration = ({sx}, {sy}, {sz})
        double3 xformOp:translate:resetOffset = ({x}, {y}, {z})
    }}

    over "ReplayGripMaterial"
    {{
        float physics:dynamicFriction = {dynamic}
        float physics:staticFriction = {static}
    }}
}}
'''


def scene_layer(raw):
    """Validate authored USD opinions without composing untrusted references."""
    from pxr import Sdf

    layer = Sdf.Layer.CreateAnonymous("candidate.usda")
    if not layer.ImportFromString(raw):
        raise ValueError("Cannot parse scene.usda")
    tool = "/World/Tool"
    material = "/World/ReplayGripMaterial"

    def attribute(path, value_type):
        spec = layer.GetAttributeAtPath(path)
        if spec is None or spec.typeName != value_type or spec.default is None:
            raise ValueError(f"Expected a default {value_type} value at {path}")
        return spec.default

    double3 = Sdf.ValueTypeNames.Double3
    floating = Sdf.ValueTypeNames.Float
    scale = tuple(attribute(f"{tool}.xformOp:scale:calibration", double3))
    offset = tuple(attribute(f"{tool}.xformOp:translate:resetOffset", double3))
    mass = attribute(f"{tool}.physics:mass", floating)
    static = attribute(f"{material}.physics:staticFriction", floating)
    dynamic = attribute(f"{material}.physics:dynamicFriction", floating)
    # Compare parsed layers so whitespace, comments and property order do not matter.
    # Only these USD opinions are admitted. Stage composition and physics remain trusted.
    allowed = Sdf.Layer.CreateAnonymous("allowed.usda")
    allowed.ImportFromString(SCENE_LAYER.format(
        mass=mass, sx=scale[0], sy=scale[1], sz=scale[2],
        x=offset[0], y=offset[1], z=offset[2], dynamic=dynamic, static=static))
    if allowed.ExportToString() != layer.ExportToString():
        raise ValueError("scene.usda contains undeclared USD opinions")
    if not (scale[0] == scale[1] == scale[2] and 0.8 <= scale[0] <= 1.6):
        raise ValueError("Tool scale must be uniform and within [0.8, 1.6]")
    if not float(np.float32(0.225)) <= mass <= float(np.float32(0.90)):
        raise ValueError("Tool mass must be within [0.225, 0.90] kg")
    if not (0.5 <= static <= 1.5 and np.isclose(dynamic, 0.8 * static, rtol=0, atol=1e-6)):
        raise ValueError("Grip friction must have static in [0.5, 1.5] and dynamic = 0.8 * static")
    if not all(-limit <= value <= limit for value, limit in zip(offset, (0.15, 0.15, 0.025))):
        raise ValueError("Tool reset offset exceeds the permitted XY or Z range")
    return {
        "tool_scale": scale[0], "tool_mass_scale": mass / float(np.float32(0.45)),
        "grip_friction_scale": static, "tool_offset_m": offset,
    }


def load(candidate):
    """Validate submission files before starting Isaac or reading the baseline reset."""
    scene = candidate / "scene.usda"
    controls = candidate / "controls.npy"
    if scene.is_symlink() or not scene.is_file() or scene.stat().st_size > 8192:
        raise ValueError(f"Missing, oversized or unsupported submission file: {scene.name}")
    return scene_layer(scene.read_text()), load_controls(controls)


def load_controls(controls):
    if (controls.is_symlink() or not controls.is_file()
            or controls.stat().st_size > 4 * CONTROL_STEPS * CONTROL_WIDTH + 2048):
        raise ValueError(f"Missing, oversized or unsupported submission file: {controls.name}")
    actions = np.load(controls, allow_pickle=False, mmap_mode="r")
    if actions.shape != (CONTROL_STEPS, CONTROL_WIDTH) or actions.dtype != np.dtype("float32"):
        raise ValueError(f"controls.npy must be float32 with shape ({CONTROL_STEPS}, {CONTROL_WIDTH})")
    if not np.isfinite(actions).all():
        raise ValueError("controls.npy contains non-finite values")
    return np.ascontiguousarray(actions)
