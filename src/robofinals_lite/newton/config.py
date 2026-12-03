"""Physics values frozen from the visual wheel reference run."""

from functools import partial

from isaaclab.utils.configclass import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_newton.physics.newton_collision_cfg import NewtonCollisionPipelineCfg
from isaaclab_newton.physics.newton_manager_cfg import NewtonShapeCfg


@configclass
class WheelCollisionCfg(NewtonCollisionPipelineCfg):
    deterministic: bool = True


@configclass
class WheelSolverCfg(MJWarpSolverCfg):
    enable_multiccd: bool = False


@configclass
class WheelNewtonCfg(NewtonCfg):
    isolated_usd_import: bool = True
    usd_ignore_paths: tuple[str, ...] = ()


def physics_cfg():
    return WheelNewtonCfg(
        num_substeps=1,
        use_cuda_graph=True,
        default_shape_cfg=NewtonShapeCfg(gap=0.00002),
        solver_cfg=WheelSolverCfg(
            disable_contacts=False,
            use_mujoco_contacts=False,
            njmax=262144,
            nconmax=65536,
            cone="elliptic",
            integrator="implicitfast",
            impratio=200,
            iterations=50,
            ls_iterations=20,
        ),
        collision_cfg=WheelCollisionCfg(broad_phase="sap", rigid_contact_max=65536),
    )


def configure_capacity(cfg):
    """Allocation profiles only; solver numerics and collision geometry are unchanged."""
    if cfg.capacity_profile == "reference":
        return
    if cfg.capacity_profile != "wheel":
        raise ValueError(f"Unknown capacity profile: {cfg.capacity_profile}")
    # Full 134,620-substep reference audit: 12,247 contacts and 1,239 constraints.
    # Keep >2.6x / >6.6x headroom, and latch overflows at every physics step.
    cfg.sim.physics.solver_cfg.nconmax = 32768
    cfg.sim.physics.solver_cfg.njmax = 8192


def install(cfg):
    from isaaclab_newton.physics import NewtonManager

    from .actuator_drives import author_implicit_drives
    from .importer import (
        patch_newton_manager_isaaclab_env_layout,
        patch_newton_model_builder_add_usd,
    )
    from .mesh_approximation import patch_newton_mesh_approximation

    patch_newton_mesh_approximation()
    patch_newton_model_builder_add_usd()
    patch_newton_manager_isaaclab_env_layout()
    NewtonManager._robofinals_prebuild_hooks = (
        partial(
            author_implicit_drives,
            robot_path=cfg.scene.robot.prim_path,
            actuators=cfg.scene.robot.actuators,
        ),
    )
