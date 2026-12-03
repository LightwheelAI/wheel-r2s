"""Author implicit actuator topology before Newton imports a USD articulation."""

import math
import re


def _joint_value(value, name):
    if not isinstance(value, dict):
        return value
    matches = [v for pattern, v in value.items() if re.fullmatch(pattern, name)]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous actuator property for {name}")
    return matches[0] if matches else None


def author_implicit_drives(stage, env_paths, *, robot_path, actuators):
    """Use the configured SI gains; USD angular drive gains are per degree.

    Newton infers POSITION versus EFFORT from the USD gains at import time.
    Updating gains through Articulation later cannot turn an already compiled
    effort actuator into a position actuator. Only configured implicit drives
    are touched; explicit torque actuators retain their authored topology.
    """
    from isaaclab.actuators import ImplicitActuatorCfg
    from pxr import Usd, UsdPhysics

    count = 0
    for _, env_path in env_paths:
        root = stage.GetPrimAtPath(robot_path.replace("{ENV_REGEX_NS}", env_path))
        if not root.IsValid():
            raise ValueError(f"Robot prim missing before Newton import: {robot_path}")
        for prim in Usd.PrimRange(root):
            linear = prim.IsA(UsdPhysics.PrismaticJoint)
            if not linear and not prim.IsA(UsdPhysics.RevoluteJoint):
                continue
            name = prim.GetName()
            matches = [
                cfg
                for cfg in actuators.values()
                if isinstance(cfg, ImplicitActuatorCfg)
                and any(re.fullmatch(pattern, name) for pattern in cfg.joint_names_expr)
            ]
            if len(matches) > 1:
                raise ValueError(f"Multiple implicit actuators select {name}")
            if not matches:
                continue
            cfg = matches[0]
            drive = UsdPhysics.DriveAPI.Apply(prim, "linear" if linear else "angular")
            scale = 1.0 if linear else math.pi / 180.0
            for value, create, factor in (
                (cfg.stiffness, drive.CreateStiffnessAttr, scale),
                (cfg.damping, drive.CreateDampingAttr, scale),
                (cfg.effort_limit_sim, drive.CreateMaxForceAttr, 1.0),
            ):
                resolved = _joint_value(value, name)
                if resolved is not None:
                    create(float(resolved) * factor)
            drive.CreateTypeAttr("force")
            count += 1
    print(f"[Newton] Authored {count} configured implicit drives before USD import", flush=True)
