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
    max_steps: int = 1_000_000
    replay_buffer_capacity: int = 200_000
    random_steps: int = 100
    training_starts: int = 100
    steps_per_update: int = 50
    log_period: int = 10
    checkpoint_period: int = 5_000
    buffer_period: int = 5_000
    encoder_type: str = "resnet-pretrained"
    load_pretrained_encoder: bool = False
    setup_mode: str = "single-arm-fixed-gripper"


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
