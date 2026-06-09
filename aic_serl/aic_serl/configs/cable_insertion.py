from dataclasses import dataclass


@dataclass(frozen=True)
class CableInsertionTrainConfig:
    """First-pass HIL-SERL configuration for the AIC cable insertion task."""

    image_keys: tuple[str, ...] = ("left", "center", "right")
    proprio_keys: tuple[str, ...] = (
        "tcp_pose",
        "tcp_vel",
        "tcp_force",
        "tcp_torque",
        "joint_pos",
        "tcp_error",
    )
    action_dim: int = 6
    batch_size: int = 256
    max_steps: int = 1_000_000
    replay_buffer_capacity: int = 200_000
    training_starts: int = 100
    steps_per_update: int = 50
    log_period: int = 10
    checkpoint_period: int = 5_000
