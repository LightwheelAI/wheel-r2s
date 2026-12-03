"""Opt-in, per-physics-step capacity audit for the pinned Newton/MJWarp backend."""

import warp as wp


@wp.kernel
def _guard(
    rigid: wp.array(dtype=int),
    nacon: wp.array(dtype=int),
    nefc: wp.array(dtype=int),
    overflow: wp.array(dtype=int),
    rigid_limit: int,
    contact_limit: int,
    constraint_limit: int,
    fault: wp.array(dtype=int),
):
    i = wp.tid()
    bits = int(0)
    if rigid[0] >= rigid_limit:
        bits = bits | 1
    if nacon[0] >= contact_limit:
        bits = bits | 2
    if nefc[i] >= constraint_limit:
        bits = bits | 4
    bits = bits | (overflow[i] << 8)
    wp.atomic_or(fault, 0, bits)


class CapacityGuard:
    """Latch any substep overflow before resets; never return a corrupted rollout."""

    def __init__(self, env):
        from isaaclab_newton.physics import NewtonManager

        if env.cfg.sim.physics.num_substeps != 1:
            raise ValueError("Capacity guard requires Newton num_substeps=1")
        self.env = env
        self.data = NewtonManager._solver.mjw_data
        self.contacts = NewtonManager._contacts
        self.fault = wp.zeros(1, dtype=int, device=env.device)
        self.original = env.sim.step
        self.native = env._physics_handles_decimation
        if self.native:
            # After collision, before solver: current collision and preceding
            # solver result. The outer sample below also checks the final solver
            # result, so every substep is covered without host synchronization.
            NewtonManager.register_post_actuator_callback(self.sample)

        def step(*args, **kwargs):
            result = self.original(*args, **kwargs)
            self.sample()
            return result

        env.sim.step = step

    def sample(self):
        d, c = self.data, self.contacts
        wp.launch(
            _guard,
            dim=d.nworld,
            inputs=[
                c.rigid_contact_count,
                d.nacon,
                d.nefc,
                d.overflow,
                c.rigid_contact_max,
                d.naconmax,
                d.njmax,
                self.fault,
            ],
            device=self.env.device,
        )

    def check(self):
        bits = int(self.fault.numpy()[0])
        if bits:
            raise RuntimeError(
                f"Physics capacity overflow (bits={bits}); discard this rollout "
                "and use the reference capacity profile or increase buffers"
            )

    def close(self):
        if self.native:
            from isaaclab_newton.physics import NewtonManager

            NewtonManager._post_actuator_callbacks.remove(self.sample)
        self.env.sim.step = self.original


@wp.kernel
def _record(
    rigid: wp.array(dtype=int),
    nacon: wp.array(dtype=int),
    nefc: wp.array(dtype=int),
    overflow: wp.array(dtype=int),
    worldid: wp.array(dtype=int),
    naconmax: int,
    count_step: int,
    peaks: wp.array(dtype=int),
    constraints: wp.array(dtype=int),
    contacts: wp.array(dtype=int),
    flags: wp.array(dtype=int),
):
    i = wp.tid()
    if i == 0:
        wp.atomic_max(peaks, 0, rigid[0])
        wp.atomic_max(peaks, 1, nacon[0])
        wp.atomic_add(peaks, 2, count_step)
    wp.atomic_max(constraints, i, nefc[i])
    wp.atomic_or(flags, i, overflow[i])
    count = int(0)
    for j in range(wp.min(nacon[0], naconmax)):
        if worldid[j] == i:
            count += 1
    wp.atomic_max(contacts, i, count)


class CapacityProbe:
    """Keep peaks on device; read back only when explicitly reporting.

    Install before graph capture. Native decimation records current collision
    and preceding solver peaks in each substep, plus the final solver result
    outside the graph. Peaks are independent, not paired contact/solver samples.
    Instrumented throughput must not be substituted for normal throughput.
    """

    def __init__(self, env):
        from isaaclab_newton.physics import NewtonManager

        if env.cfg.sim.physics.num_substeps != 1:
            raise ValueError("Capacity audit requires Newton num_substeps=1")
        self.env = env
        self.contacts = NewtonManager._contacts
        self.data = NewtonManager._solver.mjw_data
        self.peaks = wp.zeros(3, dtype=int, device=env.device)
        self.constraints = wp.zeros(self.data.nworld, dtype=int, device=env.device)
        self.world_contacts = wp.zeros_like(self.constraints)
        self.flags = wp.zeros_like(self.constraints)
        self.original = env.sim.step
        self.native = env._physics_handles_decimation
        if self.native:
            NewtonManager.register_post_actuator_callback(self.sample)

        def step(*args, **kwargs):
            result = self.original(*args, **kwargs)
            self.sample(count_step=0 if self.native else 1)
            return result

        env.sim.step = step

    def clear(self):
        for array in (self.peaks, self.constraints, self.world_contacts, self.flags):
            array.zero_()

    def sample(self, count_step=1):
        d, c = self.data, self.contacts
        wp.launch(
            _record,
            dim=d.nworld,
            inputs=[
                c.rigid_contact_count,
                d.nacon,
                d.nefc,
                d.overflow,
                d.contact.worldid,
                d.naconmax,
                count_step,
                self.peaks,
                self.constraints,
                self.world_contacts,
                self.flags,
            ],
            device=self.env.device,
        )

    def report(self):
        peaks = self.peaks.numpy().tolist()
        flags = self.flags.numpy().tolist()
        constraints = self.constraints.numpy().tolist()
        contacts = self.world_contacts.numpy().tolist()
        return dict(
            scope="per-physics-step audit; adds GPU instrumentation overhead",
            physics_dt_s=self.env.physics_dt,
            observed_physics_steps=peaks[2],
            worlds=self.data.nworld,
            newton_contacts_peak=peaks[0],
            newton_contacts_capacity=self.contacts.rigid_contact_max,
            mjwarp_contacts_peak=peaks[1],
            mjwarp_contacts_capacity=self.data.naconmax,
            contacts_peak_per_world=contacts,
            constraints_peak_per_world=constraints,
            constraints_capacity_per_world=self.data.njmax,
            overflow_flags_per_world=flags,
            passed=(
                peaks[2] > 0
                and not any(flags)
                and peaks[0] < self.contacts.rigid_contact_max
                and peaks[1] < self.data.naconmax
                and max(constraints) < self.data.njmax
            ),
        )

    def close(self):
        if self.native:
            from isaaclab_newton.physics import NewtonManager

            NewtonManager._post_actuator_callbacks.remove(self.sample)
        self.env.sim.step = self.original
