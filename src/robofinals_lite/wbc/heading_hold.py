"""Relative heading feedback from a sampled IMU, with no world-pose input."""

import math

import numpy as np
import torch


class ImuHeadingHold:
    """Track the integral of commanded yaw rate after navigation first starts.

    Before navigation, manipulation can rotate the free base without heading
    correction. Once a navigation command arrives, the heading reference is the
    integral of yaw commands relative to the orientation at reset. The estimator
    keeps sampling throughout; it never reads a simulator quaternion or position.
    """

    # Homie V2 switches from its standing network to walking at command norm
    # 0.05. Heading feedback alone must not repeatedly cross that boundary
    # while the caller requests a stop.
    stationary_yaw_rate_limit = 0.04

    def __init__(self, *, sample_dt, control_dt, gain, device, num_envs=1):
        if not all(math.isfinite(v) and v > 0 for v in (sample_dt, control_dt, gain)):
            raise ValueError("Heading hold periods and gain must be finite and positive")
        self.sample_dt, self.control_dt, self.gain = sample_dt, control_dt, gain
        self.heading = torch.zeros(num_envs, dtype=torch.float64, device=device)
        self.previous_rate = torch.zeros_like(self.heading)
        self.valid = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.reference = np.zeros(num_envs, dtype=np.float64)
        self.active = np.zeros(num_envs, dtype=bool)
        self.samples = np.zeros(num_envs, dtype=np.int64)
        self._warp_state = None
        if self.heading.is_cuda:
            import warp as wp

            wp.init()
            self._warp_state = [
                wp.from_torch(value) for value in (self.heading, self.previous_rate, self.valid)
            ]
        self.reset()

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else np.asarray(env_ids)
        self.heading[ids] = 0
        self.previous_rate[ids] = 0
        self.valid[ids] = False
        self.reference[ids] = 0
        self.active[ids] = False
        self.samples[ids] = 0

    def update(self, gravity_b, gyro_b):
        # For unit body gravity g, Euler yaw rate is
        # -(g_y * omega_y + g_z * omega_z) / (g_y**2 + g_z**2).
        # This accounts for roll/pitch instead of integrating body gyro Z alone.
        if self._warp_state is not None:
            import warp as wp

            from .heading_kernel import integrate_heading

            wp.launch(
                integrate_heading,
                dim=len(self.heading),
                inputs=[
                    wp.from_torch(gravity_b),
                    wp.from_torch(gyro_b),
                    *self._warp_state,
                    self.sample_dt * 0.5,
                ],
                stream=wp.stream_from_torch(torch.cuda.current_stream(self.heading.device)),
            )
            self.samples += 1
            return
        g, omega = gravity_b.reshape(-1, 3), gyro_b.reshape(-1, 3)
        denominator = (g[:, 1].square() + g[:, 2].square()).clamp_min(0.01)
        rate = (-(g[:, 1] * omega[:, 1] + g[:, 2] * omega[:, 2]) / denominator).double()
        increment = (self.previous_rate + rate) * (self.sample_dt * 0.5)
        self.heading.add_(torch.where(self.valid, increment, 0.0))
        self.previous_rate.copy_(rate)
        self.valid.fill_(True)
        self.samples += 1

    def correct(self, navigation):
        result = np.asarray(navigation, dtype=float).copy()
        measured = self.heading.cpu().numpy()
        if (
            result.shape != (len(self.heading), 3)
            or not np.isfinite(result).all()
            or not np.isfinite(measured).all()
        ):
            raise ValueError("Invalid heading feedback input")
        navigation_requested = np.linalg.norm(result, axis=1) > 1e-4
        self.active |= navigation_requested
        self.reference += result[:, 2] * self.control_dt
        error = (self.reference - measured + math.pi) % (2 * math.pi) - math.pi
        limit = np.where(navigation_requested, 0.15, self.stationary_yaw_rate_limit)
        correction = np.clip(self.gain * error, -limit, limit)
        result[self.active, 2] = np.clip(result[:, 2] + correction, -0.4, 0.4)[self.active]
        return result
