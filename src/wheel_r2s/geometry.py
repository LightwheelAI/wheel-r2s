"""Evaluate landmarks on the same tool asset that is loaded into Newton."""

from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics

TOOL_PRIM = "/World/Tool"
BASE_GRIP_CENTER = (0.165, -0.1425, 0.0)


def build_tool(source: Path, output: Path, calibration):
    scale = calibration["tool_scale"]
    mass = calibration["tool_mass_scale"]
    friction = calibration["grip_friction_scale"]
    if (scale, mass, friction) == (1.0, 1.0, 1.0):
        return source

    stage = Usd.Stage.Open(str(source))
    composed = Usd.Stage.Open(stage.Flatten())
    root = composed.GetPrimAtPath(TOOL_PRIM)
    if scale != 1.0:
        matrix = Gf.Matrix4d().SetScale(scale)
        for child in root.GetChildren():
            xf = UsdGeom.Xformable(child)
            if not xf:
                continue
            local = xf.GetLocalTransformation()
            xf.ClearXformOpOrder()
            xf.AddTransformOp(opSuffix="calibration").Set(local * matrix)

    properties = UsdPhysics.MassAPI(root)
    for attribute, factor in (
        (properties.GetMassAttr(), mass),
        (properties.GetCenterOfMassAttr(), scale),
        (properties.GetDiagonalInertiaAttr(), mass * scale * scale),
    ):
        attribute.Set(attribute.Get() * factor)
    grip = UsdPhysics.MaterialAPI(composed.GetPrimAtPath("/World/ReplayGripMaterial"))
    for attribute in (grip.GetStaticFrictionAttr(), grip.GetDynamicFrictionAttr()):
        attribute.Set(attribute.Get() * friction)

    if not composed.GetRootLayer().Export(str(output)):
        raise RuntimeError(f"Could not write calibrated tool asset {output}")
    return output


def landmarks_and_dimensions(asset):
    stage = Usd.Stage.Open(str(asset))
    tool = stage.GetPrimAtPath(TOOL_PRIM)
    rotor = stage.GetPrimAtPath(f"{TOOL_PRIM}/socket_rotor")
    cap = UsdGeom.Mesh.Get(stage, f"{TOOL_PRIM}/socket_rotor/socket_back_cap")
    grip = UsdGeom.Capsule.Get(stage, f"{TOOL_PRIM}/socket_handle")
    shaft = UsdGeom.Capsule.Get(stage, f"{TOOL_PRIM}/socket_handle_shaft")
    cache = UsdGeom.XformCache()
    root_inverse = cache.GetLocalToWorldTransform(tool).GetInverse()

    def local(prim):
        return cache.GetLocalToWorldTransform(prim) * root_inverse

    cap_transform = local(cap.GetPrim())
    cap_end = max(cap_transform.Transform(point)[0] for point in cap.GetPointsAttr().Get())
    grip_front = grip.GetHeightAttr().Get() / 2 + grip.GetRadiusAttr().Get()
    points = np.array([local(rotor).ExtractTranslation(), [cap_end, 0, 0],
                       local(grip.GetPrim()).Transform((0, 0, grip_front)),
                       local(shaft.GetPrim()).ExtractTranslation()])
    return points, 1000 * np.linalg.norm(points[1:3] - points[0], axis=1)
