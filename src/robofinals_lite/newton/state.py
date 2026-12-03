"""Newton state synchronization capability."""

import logging
from typing import Any

_log = logging.getLogger(__name__)


def _invalidate_derived_motion(data: Any) -> None:
    # Newton root writes update the COM velocity but leave these lazy views at
    # the current timestamp. Invalidate the parent link velocity as well as its
    # body-frame children: refreshing the gyro alone still reads the old parent.
    for name in (
        "_root_link_vel_w",
        "_body_link_vel_w",
        "_root_link_lin_vel_b",
        "_root_link_ang_vel_b",
        "_root_com_lin_vel_b",
        "_root_com_ang_vel_b",
        "_projected_gravity_b",
        "_heading_w",
    ):
        buffer = getattr(data, name, None)
        if buffer is not None:
            buffer.timestamp = -1.0


class NewtonStateSynchronizer:
    def prepare_runtime(self, env: Any) -> None:
        """Finish deferred graph warmup before any episode state is installed.

        The upstream RTX capture path eagerly simulates once to allocate solver
        scratch buffers. Leaving that work until the first action silently adds
        a physics step to the first episode. Capture after environment creation;
        the ordinary first reset then writes the requested state and clears the
        solver history. No extra steps or state restoration occur in an episode.
        """
        from isaaclab.physics import PhysicsManager
        from isaaclab_newton.physics import NewtonManager

        cfg, device = PhysicsManager._cfg, PhysicsManager._device
        if not (
            NewtonManager._graph_capture_pending
            and cfg is not None
            and cfg.use_cuda_graph
            and "cuda" in device
        ):
            return
        NewtonManager._graph_capture_pending = False
        # set_decimation() belongs to the active solver-manager subclass. The
        # base class still has decimation=1, while graph storage is base-owned.
        NewtonManager._graph = env.sim.physics_manager._capture_relaxed_graph(device)
        if NewtonManager._graph is None:
            _log.warning("Newton startup graph capture failed; using eager execution")
        else:
            _log.info("Newton graph warmup completed before the first episode reset")

    def reset_episode_buffers(self, env: Any, env_ids: Any) -> None:
        """Clear episode-local solver history and refresh motion sensor views.

        Call after reset state writes and before computing reset observations.
        This does not change generalized coordinates, velocities or targets.
        """
        if len(env_ids) == 0:
            return
        import warp as wp
        from isaaclab_newton.physics import NewtonManager
        from newton import eval_fk
        from newton.solvers import SolverMuJoCo

        solver = NewtonManager._solver
        if isinstance(solver, SolverMuJoCo):
            # Use the manager's world mapping, including partial environment
            # resets. The flags=0 public API clears only internal warm-start /
            # applied-force buffers; it preserves the state just restored.
            dirty = NewtonManager._world_reset_mask
            mask = wp.from_torch(wp.to_torch(dirty).bool())
            solver.reset(NewtonManager._state_0, world_mask=mask, flags=0)
        # State writes invalidate FK but do not mark Fabric transforms dirty.
        # Refresh only the reset articulations before any reset RGB is rendered;
        # otherwise camera metadata changes while Replicator depicts old poses.
        state = NewtonManager._state_0
        eval_fk(
            NewtonManager._model,
            state.joint_q,
            state.joint_qd,
            state,
            NewtonManager._fk_reset_mask,
        )
        NewtonManager._mark_state_dirty()
        for robot in env.scene.articulations.values():
            robot.data._fk_timestamp = robot.data._sim_timestamp
            _invalidate_derived_motion(robot.data)

    def reset(self, env: Any, env_ids: Any = None) -> None:
        del env_ids
        env.sim.reset(soft=False)

    def reset_sim(self, env: Any) -> None:
        env.sim.reset(soft=False)

    def sync_after_state_reset(self, env: Any) -> None:
        from isaaclab_newton.physics import NewtonManager

        NewtonManager._mark_state_dirty()
        NewtonManager.sync_transforms_to_usd()
        NewtonManager.sync_particles_to_usd()
        env.scene.update(dt=0.0)

    def write_robot_startup_state(
        self, robot: Any, position: Any, rotation_xyzw: Any, env_ids: Any
    ) -> None:
        setter = getattr(robot, "set_root_startup_state", None)
        if not callable(setter):
            return
        try:
            setter(position=position, rotation_xyzw=rotation_xyzw, env_ids=env_ids)
        except TypeError:
            import torch

            setter(torch.concat([position, rotation_xyzw], dim=-1), env_ids=env_ids)
