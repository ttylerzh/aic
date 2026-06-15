"""SERL training configs for AIC tasks."""

from aic_serl.configs.cable_insertion import (
    CableInsertionTrainConfig,
    make_cable_insertion_observation_adapter,
    make_cable_insertion_observation_spec,
)

__all__ = [
    "CableInsertionTrainConfig",
    "make_cable_insertion_observation_adapter",
    "make_cable_insertion_observation_spec",
]
