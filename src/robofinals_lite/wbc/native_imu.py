"""Sample the simulated IMU inside Newton's decimated physics graph."""

import warp as wp

from .heading_kernel import integrate_heading


@wp.kernel
def read_imu(
    root: wp.array(dtype=wp.transform),
    velocity: wp.array(dtype=wp.spatial_vector),
    gravity: wp.array(dtype=wp.vec3),
    gravity_b: wp.array(dtype=wp.vec3),
    gyro_b: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    rotation = wp.transform_get_rotation(root[i])
    v = velocity[i]
    gravity_b[i] = wp.quat_rotate_inv(rotation, gravity[i])
    # Isaac Lab's COM velocity is [linear, angular], including its Warp view.
    gyro_b[i] = wp.quat_rotate_inv(rotation, wp.vec3(v[3], v[4], v[5]))


class NativeImuSampler:
    """Produce the same gravity/gyro channels as Lab, at each physics step.

    Robot state is used only to synthesize these simulated sensor channels.
    The heading controller still receives gravity and gyro, never world pose.
    Keep arrays alive for the full lifetime of the captured physics graph.
    """

    def __init__(self, env, heading_hold):
        from isaaclab_newton.physics import NewtonManager

        if heading_hold._warp_state is None:
            raise ValueError("Native IMU integration requires a CUDA heading estimator")
        self.device = env.device
        self.heading_hold = heading_hold
        data = env.scene["robot"].data
        self.root = data.root_link_pose_w.warp
        self.velocity = data.root_com_vel_w.warp
        self.gravity = data.GRAVITY_VEC_W.warp
        self.gravity_b = wp.zeros(env.num_envs, dtype=wp.vec3, device=env.device)
        self.gyro_b = wp.zeros_like(self.gravity_b)
        self.channels = [
            wp.array(ptr=a.ptr, shape=(env.num_envs, 3), dtype=wp.float32, device=env.device)
            for a in (self.gravity_b, self.gyro_b)
        ]
        NewtonManager.register_post_actuator_callback(self.sample_and_integrate)

    def sample(self):
        wp.launch(
            read_imu,
            dim=len(self.gravity_b),
            inputs=[self.root, self.velocity, self.gravity, self.gravity_b, self.gyro_b],
            device=self.device,
        )

    def sample_and_integrate(self):
        self.sample()
        h = self.heading_hold
        wp.launch(
            integrate_heading,
            dim=len(self.gravity_b),
            inputs=[*self.channels, *h._warp_state, h.sample_dt * 0.5],
            device=self.device,
        )
