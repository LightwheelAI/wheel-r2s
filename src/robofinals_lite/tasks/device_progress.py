"""Device-resident task state with host copies only for requested diagnostics."""

import torch
import warp as wp

from .progress_kernel import update_progress

CHECK_NAMES = (
    "upright",
    "feet_do_not_tunnel_through_floor",
    "pickup_lift_at_least_8_cm",
    "carried_at_least_15_cm",
    "both_feet_lift",
    "alternating_support",
    "grip_point_drift_under_20_mm",
    "grip_rotation_under_15_degrees",
    "socket_engaged_within_4_mm",
    "screw_rotation_and_pitch",
    "socket_withdrawn_at_least_4_cm",
    "facing_wheel_during_engagement",
)


class DeviceProgress:
    def __init__(self, count, device):
        wp.init()
        self.state = torch.zeros((count, 50), dtype=torch.float64, device=device)
        self.values = torch.zeros((count, 3), dtype=torch.float32, device=device)
        self.checks = torch.zeros((count, 12), dtype=torch.bool, device=device)
        self._all_active = torch.ones(count, dtype=torch.bool, device=device)
        self._outputs = [wp.from_torch(x) for x in (self.state, self.values, self.checks)]

    def reset(self, ids):
        self.state[ids] = 0
        self.values[ids] = 0
        self.checks[ids] = False

    def update(self, root, bodies, tool, screw, forces, commands, body_ids, *, active=None):
        tensors = (root, bodies, tool, screw, forces, commands)
        stream = (
            wp.stream_from_torch(torch.cuda.current_stream(self.state.device))
            if self.state.is_cuda
            else None
        )
        wp.launch(
            update_progress,
            dim=len(self.state),
            inputs=[
                *[wp.from_torch(x) for x in tensors],
                *body_ids,
                wp.from_torch(self._all_active if active is None else active),
                *self._outputs,
            ],
            device=str(self.state.device),
            stream=stream,
        )
        return self.values

    def metrics(self, index):
        s = self.state[index].cpu().tolist()
        return dict(
            picked_up=bool(s[38]),
            motion_started=bool(s[39]),
            minimum_root_height_m=s[21],
            maximum_tilt_rad=s[22],
            minimum_sole_height_m=s[23],
            maximum_grip_drift_m=s[24],
            maximum_grip_rotation_deg=s[25],
            maximum_pickup_rotation_deg=s[26],
            carried_distance_m=s[27],
            turn_angle_rad=s[28],
            engagement_min_error_m=s[30],
            foot_lift_range_m=[s[33] - s[31], s[34] - s[32]],
            single_support_samples=[int(s[35]), int(s[36])],
        )

    def acceptance(self, index):
        values = self.checks[index].cpu().tolist()
        return dict(passed=all(values), checks=dict(zip(CHECK_NAMES, values)))


class ProgressView:
    """Compatibility diagnostics; never accessed by the per-step GPU path."""

    def __init__(self, state, index):
        self.device_progress, self.index = state, index

    @property
    def pickup(self):
        return True if bool(self.device_progress.state[self.index, 38]) else None

    @property
    def max_carry(self):
        return float(self.device_progress.state[self.index, 27])

    def metrics(self):
        return self.device_progress.metrics(self.index)

    def __getitem__(self, key):
        indices = dict(
            angle_deg=44,
            axial_m=45,
            lateral_m=46,
            pitch_residual_m=47,
            tilt_deg=48,
            rotation_and_pitch_passed=49,
        )
        value = float(self.device_progress.state[self.index, indices[key]])
        return bool(value) if key == "rotation_and_pitch_passed" else value
