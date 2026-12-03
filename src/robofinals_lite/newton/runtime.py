"""Local reductions of redundant host work in the pinned Newton backend."""

from functools import wraps


def skip_clean_wrench_resets(composer):
    """Avoid seven GPU memsets when an inactive composer is already clean.

    Public force setters mark the composer active/dirty. Partial resets and
    every active or dirty reset still take the original backend path. Scope
    this to environment-owned instances rather than patching Isaac Lab globally.
    """
    original = composer.reset

    @wraps(original)
    def reset(env_ids=None, env_mask=None):
        if env_ids is None and env_mask is None and not composer.active and not composer._dirty:
            return
        return original(env_ids, env_mask)

    composer.reset = reset


def optimize_runtime(scene, *, capture_actuators=True):
    for asset in (*scene.articulations.values(), *scene.rigid_objects.values()):
        skip_clean_wrench_resets(asset._instantaneous_wrench_composer)
    if capture_actuators:
        for robot in scene.articulations.values():
            capture_implicit_actuators(robot)


def capture_implicit_actuators(robot):
    """Capture the existing implicit-actuator computation without rewriting it.

    Commands and PD diagnostic torques still update every physics step. The
    original kernels read live joint states and target buffers on each replay.
    Stateful or custom actuator types keep Isaac Lab's ordinary eager path.
    """
    import torch
    import warp as wp
    from isaaclab.actuators import ImplicitActuator

    if not str(robot.device).startswith("cuda") or getattr(robot, "_has_newton_actuators", False):
        return
    if not robot.actuators or any(
        type(a) is not ImplicitActuator for a in robot.actuators.values()
    ):
        return
    original = robot._apply_actuator_model
    stream = torch.cuda.Stream(device=robot.device)
    stream.wait_stream(torch.cuda.current_stream(robot.device))
    with torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
        original()  # Compile kernels and allocate lazy views before capture.
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    # RTX uses CUDA on background threads; relaxed capture confines restrictions
    # to this non-blocking stream, like Newton's RTX-compatible physics capture.
    with (
        torch.cuda.graph(graph, stream=stream, capture_error_mode="relaxed"),
        wp.ScopedStream(wp.stream_from_torch(stream), sync_enter=False),
    ):
        original()
    torch.cuda.current_stream(robot.device).wait_stream(stream)

    @wraps(original)
    def apply():
        graph.replay()

    apply.eager = original
    apply.graph = graph
    robot._apply_actuator_model = apply


def validate_actuator_graph(robot):
    """Compare live-target graph results with the unchanged eager implementation."""
    import torch
    import warp as wp

    apply = robot._apply_actuator_model
    if not hasattr(apply, "eager"):
        raise RuntimeError("Implicit actuator graph was not installed")
    data = robot.data
    targets = (data._joint_pos_target, data._joint_vel_target, data._joint_effort_target)
    saved = [wp.to_torch(value).clone() for value in targets]
    actuator_outputs = [(a, a.computed_effort, a.applied_effort) for a in robot.actuators.values()]

    def outputs():
        return [
            wp.to_torch(value).clone()
            for value in (
                robot._joint_pos_target_sim,
                robot._joint_vel_target_sim,
                robot._joint_effort_target_sim,
                data.computed_torque.warp,
                data.applied_torque.warp,
                data.soft_joint_vel_limits.warp,
            )
        ]

    try:
        for shift in (0.0, 0.01, -0.02):
            for value, initial in zip(targets, saved):
                wp.to_torch(value).copy_(initial + shift)
            apply.eager()
            expected = outputs()
            apply()
            actual = outputs()
            for a, b in zip(actual, expected):
                assert torch.equal(a, b), "Captured actuator computation differs from eager"
    finally:
        for actuator, computed, applied in actuator_outputs:
            actuator.computed_effort, actuator.applied_effort = computed, applied
        for value, initial in zip(targets, saved):
            wp.to_torch(value).copy_(initial)
        apply()
