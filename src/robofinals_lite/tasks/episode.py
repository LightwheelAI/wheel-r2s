"""Per-environment reward and consecutive-success state for native tasks."""

from __future__ import annotations

import math

import torch


class EpisodeLedger:
    """Advance once per physical control step, including after partial resets."""

    def __init__(self, count, device, *, dt, hold_s=0.5, discount=0.99):
        if not (
            math.isfinite(dt)
            and dt > 0
            and math.isfinite(hold_s)
            and hold_s > 0
            and math.isfinite(discount)
            and 0 < discount <= 1
        ):
            raise ValueError("Invalid episode timing or discount")
        self.dt, self.discount = dt, discount
        self.hold_steps = math.ceil(hold_s / dt)
        self.last_step = torch.full((count,), -1, dtype=torch.long, device=device)
        self.hold = torch.zeros_like(self.last_step)
        self.potential = torch.zeros(count, device=device)
        self.reward = torch.zeros_like(self.potential)
        self.success = torch.zeros(count, dtype=torch.bool, device=device)
        self.failure = torch.zeros_like(self.success)

    def reset(self, env_ids):
        self.last_step[env_ids] = -1
        for value in (self.hold, self.potential, self.reward, self.success, self.failure):
            value[env_ids] = 0

    def update(self, step, potential, candidate, failure):
        if not torch.isfinite(potential).all():
            raise RuntimeError("Nonfinite task potential")
        fresh = step != self.last_step
        advancing = fresh & (step > 0)
        initial = fresh & (step == 0)
        held = torch.where(candidate, self.hold + 1, 0)
        self.hold[advancing] = held[advancing]
        self.hold[initial] = 0
        self.failure[fresh] = (failure & (step > 0))[fresh]
        self.success[fresh] = ((self.hold >= self.hold_steps) & ~failure)[fresh]
        # A true terminal state has zero potential. Time limits retain their
        # potential because learners bootstrap from info['final_obs'].
        successor = torch.where(self.success | self.failure, 0.0, potential)
        reward = (
            self.discount * successor
            - self.potential
            + 10.0 * self.success
            - 10.0 * self.failure
            - 0.01 * self.dt
        )
        self.reward[advancing] = reward[advancing]
        self.reward[initial] = 0
        self.potential[fresh] = potential[fresh]
        self.last_step[fresh] = step[fresh]
