"""Task selection and the default wrench episode duration."""

INSTRUCTIONS = {
    "wrench": "Pick up the socket wrench from the lift, walk to the right-front wheel, tighten the mounting screw, and withdraw the wrench.",
}


def configure_task(cfg):
    if cfg.task_mode not in INSTRUCTIONS:
        raise ValueError(f"Unknown wheel task mode: {cfg.task_mode}")
    if cfg.episode_length_s is None:
        cfg.episode_length_s = 180.0
