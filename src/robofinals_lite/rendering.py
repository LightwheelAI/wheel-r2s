"""Asset-authored visual settings shared by scene observations and replay."""

from __future__ import annotations

import math


def apply_render_profile(stage, profile, num_envs):
    """Only shader/light inputs are allowed; never bind a material or edit physics."""
    from pxr import Gf, Sdf, Usd, UsdLux, UsdShade

    shader_inputs = {
        "diffuse_color_constant": "Color3f",
        "diffuse_tint": "Color3f",
        "metallic_constant": "Float",
        "reflection_roughness_constant": "Float",
    }
    edits = []
    for env_id in range(num_envs):
        for edit in profile["edits"]:
            path = edit["path"].replace("{ENV_NS}", f"/World/envs/env_{env_id}")
            prim = stage.GetPrimAtPath(path)
            if not prim:
                raise ValueError("Missing visual prim: " + path)
            name = edit["name"].removeprefix("inputs:")
            allowed = (
                shader_inputs
                if prim.IsA(UsdShade.Shader)
                else ({"intensity": "Float"} if prim.HasAPI(UsdLux.LightAPI) else {})
            )
            if not edit["name"].startswith("inputs:") or allowed.get(name) != edit["typename"]:
                raise ValueError(f"Not a supported visual input: {path}.{edit['name']}")
            value = edit["value"]
            values = value if isinstance(value, list) else [value]
            if not all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in values):
                raise ValueError("Invalid visual input value")
            if edit["typename"] == "Color3f":
                if len(values) != 3:
                    raise ValueError("Visual colors need three components")
                value = Gf.Vec3f(*value)
            edits.append((prim, edit["name"], getattr(Sdf.ValueTypeNames, edit["typename"]), value))

    layer = Sdf.Layer.CreateAnonymous("replay_visuals.usda")
    stage.GetSessionLayer().subLayerPaths.insert(0, layer.identifier)
    applied = []
    with Usd.EditContext(stage, layer):
        for prim, name, value_type, value in edits:
            attr = prim.CreateAttribute(name, value_type, custom=False)
            before = str(attr.Get())
            attr.Set(value)
            applied.append(
                dict(path=str(prim.GetPath()), input=name, before=before, after=str(attr.Get()))
            )
    import carb

    settings = carb.settings.get_settings()
    for key, value in profile["settings"].items():
        settings.set(key, value)
    return dict(
        source=profile["source_path"],
        sha256=profile["source_sha256"],
        settings={key: settings.get(key) for key in profile["settings"]},
        camera=profile.get("camera"),
        observation_cameras=profile.get("observation_cameras"),
        edits=applied,
        warmup_renders=profile["warmup_renders"],
        renders_per_frame=profile["renders_per_frame"],
    )


def configure_camera(camera, config, width, height):
    """The viewport and offscreen product share the same approved camera."""
    from pxr import Gf, UsdGeom

    camera.GetFocalLengthAttr().Set(config["focal"])
    camera.GetHorizontalApertureAttr().Set(config["aperture"])
    camera.GetVerticalApertureAttr().Set(config["aperture"] * height / width)
    camera.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 100.0))
    camera.GetFStopAttr().Set(0.0)
    xform = UsdGeom.Xformable(camera)
    xform.MakeMatrixXform().Set(
        Gf.Matrix4d()
        .SetLookAt(Gf.Vec3d(*config["eye"]), Gf.Vec3d(*config["target"]), Gf.Vec3d(0, 0, 1))
        .GetInverse()
    )
    xform.SetResetXformStack(True)
