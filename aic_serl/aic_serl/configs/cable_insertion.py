from dataclasses import dataclass, field

from aic_serl.adapters import ImageCrop, ObservationAdapter, SerlObservationSpec


@dataclass(frozen=True)
class CableInsertionTrainConfig:
    """First-pass HIL-SERL configuration for the AIC cable insertion task."""

    image_keys: tuple[str, ...] = ("left", "center", "right")
    image_shape: tuple[int, int, int] = (128, 128, 3)
    # Optional source-image crops before resizing to image_shape.
    # Format per camera: (y0, y1, x0, x1) in original image pixel coordinates.
    # Leave empty to use full-frame resize.
    image_crops: dict[str, tuple[int, int, int, int]] = field(
        default_factory=lambda: {
            # format: (y0, y1, x0, x1)
            "center": (250, 850, 300, 900),
            "left": (250, 850, 300, 900),
            "right": (250, 850, 300, 900),
        }
    )
    proprio_keys: tuple[str, ...] = (
        "tcp_pose",
        "tcp_vel",
        "tcp_force",
        "tcp_torque",
    )
    action_dim: int = 3
    batch_size: int = 256
    cta_ratio: int = 2
    discount: float = 0.97
    max_steps: int = 20000
    actor_max_episode_steps: int = 300
    intervention_extra_steps: int = 180
    replay_buffer_capacity: int = 10000
    random_steps: int = 0
    training_starts: int = 100
    steps_per_update: int = 50
    log_period: int = 10
    checkpoint_period: int = 1000
    buffer_period: int = 200
    encoder_type: str = "resnet-pretrained"
    load_pretrained_encoder: bool = True
    setup_mode: str = "single-arm-fixed-gripper"

    # Target-port-centered xyz safety box, similar to HIL-SERL
    # ABS_POSE_LIMIT_LOW/HIGH. These offsets are in base_link coordinates and
    # are added to the current task port frame.
    workspace_safety_enabled: bool = True
    workspace_safety_low_offset: tuple[float, float, float] = (-0.06, -0.06, -0.03)
    workspace_safety_high_offset: tuple[float, float, float] = (0.06, 0.06, 0.22)

    # Rule-based online intervention. When a rule fires, the actor temporarily
    # replaces policy actions with the ground-truth insertion expert.
    auto_intervention_enabled: bool = True
    auto_intervention_force_threshold: float = 0.0
    auto_intervention_force_delta_threshold: float = 12.0
    auto_intervention_force_baseline_steps: int = 8
    auto_intervention_no_z_progress_steps: int = 20
    auto_intervention_min_z_progress: float = 0.0001
    auto_intervention_min_z_action: float = 0.35
    auto_intervention_timeout_step: int = 80
    auto_intervention_takeover_steps: int = 8
    auto_intervention_expert_linear_gain: float = 4.0
    auto_intervention_expert_z_step: float = 0.002
    auto_intervention_expert_min_z_offset: float = -0.03
    auto_intervention_min_expert_action_norm: float = 0.15
    auto_intervention_full_takeover_probability: float = 0.3
    auto_intervention_full_takeover_warmup_episodes: int = 0
    auto_intervention_full_takeover_warmup_probability: float = 1.0

    auto_intervention_recover_z_offset: float = 0.08
    auto_intervention_full_z_offset: float = 0.2
    auto_intervention_escape_enabled: bool = True
    auto_intervention_escape_distance: float = 0.01
    auto_intervention_escape_z_offset: float = 0.0
    auto_intervention_escape_tolerance: float = 0.006
    auto_intervention_escape_max_steps: int = 24
    auto_intervention_retract_steps: int = 8
    auto_intervention_retract_action: float = 0.35
    auto_intervention_lift_z_offset: float = 0.16
    auto_intervention_lift_min_raise: float = 0.10
    auto_intervention_lift_tolerance: float = 0.005
    auto_intervention_lift_max_steps: int = 40
    auto_intervention_lift_action: float = 0.7
    auto_intervention_lift_position_stiffness: tuple[float, ...] = (
        150.0,
        150.0,
        150.0,
        150.0,
        150.0,
        150.0,
    )
    auto_intervention_lift_position_damping: tuple[float, ...] = (
        100.0,
        100.0,
        100.0,
        100.0,
        100.0,
        100.0,
    )
    auto_intervention_lift_wrench_feedback_gains: tuple[float, ...] = (
        0.5,
        0.5,
        0.5,
        0.0,
        0.0,
        0.0,
    )
    auto_intervention_align_steps: int = 24
    auto_intervention_align_tolerance: float = 0.006
    auto_intervention_full_insert_align_tolerance: float = 0.01
    auto_intervention_full_insert_max_steps: int = 120
    auto_intervention_full_hold_steps: int = 8


def make_cable_insertion_observation_spec(
    config: CableInsertionTrainConfig | None = None,
) -> SerlObservationSpec:
    config = config or CableInsertionTrainConfig()
    return SerlObservationSpec(
        image_keys=config.image_keys,
        image_shape=config.image_shape,
        state_keys=config.proprio_keys,
    )


def make_cable_insertion_observation_adapter(
    config: CableInsertionTrainConfig | None = None,
) -> ObservationAdapter:
    config = config or CableInsertionTrainConfig()
    return ObservationAdapter(
        spec=make_cable_insertion_observation_spec(config),
        image_crops={
            key: ImageCrop(y0=crop[0], y1=crop[1], x0=crop[2], x1=crop[3])
            for key, crop in config.image_crops.items()
        },
    )
