"""Validate and describe the portable robot sensor configuration without Kit."""

import math

import yaml


def load_profiles(path, *, control_period_s=0.02, physics_period_s=0.001):
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict) or data.get("schema") != "robofinals.robot_sensors.v1":
        raise ValueError("Unsupported robot sensor schema")
    cameras = data.get("cameras", {})
    if "head" not in cameras or not data.get("profiles"):
        raise ValueError("Sensor configuration requires head camera and profiles")
    sensor_names, observation_keys = set(), {"proprio"}

    def positive(value):
        return isinstance(value, (int, float)) and not isinstance(value, bool) and (
            math.isfinite(value) and value > 0
        )

    def vector(spec, key, size):
        value = spec.get(key)
        if not isinstance(value, list) or len(value) != size or any(
            not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(x)
            for x in value
        ):
            raise ValueError(f"{name}.{key} must have {size} finite numbers")
        return value

    for name, spec in cameras.items():
        parent = spec.get("parent", "")
        if not parent.startswith("Robot/") or any(p in ("", ".", "..") for p in parent.split("/")):
            raise ValueError(f"{name}.parent must be a relative link below Robot/")
        for key, seen in (("sensor_name", sensor_names), ("observation_key", observation_keys)):
            value = spec.get(key)
            if not isinstance(value, str) or not value.isidentifier() or value in seen:
                raise ValueError(f"{name}.{key} must be a unique identifier")
            seen.add(value)
        vector(spec, "position_m", 3)
        quat = vector(spec, "quaternion_xyzw", 4)
        if not math.isclose(sum(x * x for x in quat), 1.0, abs_tol=1e-5):
            raise ValueError(f"{name}.quaternion_xyzw must be normalized")
        if spec.get("convention") != "world":
            raise ValueError(f"{name}.convention must be world (+X forward, +Z up)")
        for key in ("width", "height"):
            if type(spec.get(key)) is not int or spec[key] <= 0:
                raise ValueError(f"{name}.{key} must be a positive integer")
        for key in ("period_s", "focal_length", "horizontal_aperture", "vertical_aperture"):
            if not positive(spec.get(key)):
                raise ValueError(f"{name}.{key} must be finite and positive")
        near, far = vector(spec, "clipping_range_m", 2)
        if not 0 < near < far:
            raise ValueError(f"{name}.clipping_range_m must satisfy 0 < near < far")
        for dt in (control_period_s, physics_period_s):
            ratio = spec["period_s"] / dt
            if ratio < 1 or not math.isclose(ratio, round(ratio), abs_tol=1e-6):
                raise ValueError(f"{name}.period_s must be an integer multiple of {dt}")
    for profile, names in data["profiles"].items():
        if not isinstance(names, list) or "head" not in names or len(names) != len(set(names)):
            raise ValueError(f"{profile} must list unique cameras including head")
        if any(name not in cameras for name in names):
            raise ValueError(f"{profile} references an unknown camera")
    if cameras["head"]["observation_key"] != "rgb":
        raise ValueError("Head observation_key must remain rgb for the GR00T adapter")
    return data


def intrinsic_matrix(spec):
    """Pixel-space pinhole K; optical USD units cancel in focal/aperture ratios."""
    return [
        [spec["width"] * spec["focal_length"] / spec["horizontal_aperture"], 0, spec["width"] / 2],
        [0, spec["height"] * spec["focal_length"] / spec["vertical_aperture"], spec["height"] / 2],
        [0, 0, 1],
    ]
