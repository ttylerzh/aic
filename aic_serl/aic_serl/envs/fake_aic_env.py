import gymnasium as gym
import numpy as np

from aic_serl.configs import (
    CableInsertionTrainConfig,
    make_cable_insertion_observation_spec,
)


class FakeAICEnv(gym.Env):
    """Space-only environment matching upstream SERL obs_horizon=1 wrappers."""

    metadata = {"render_modes": []}

    def __init__(self, config: CableInsertionTrainConfig | None = None):
        super().__init__()
        spec = make_cable_insertion_observation_spec(config)
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(3,), dtype=np.float32
        )
        self.observation_space = gym.spaces.Dict(
            {
                "state": gym.spaces.Box(
                    -np.inf, np.inf, shape=(1, spec.state_dim), dtype=np.float32
                ),
                **{
                    key: gym.spaces.Box(
                        0, 255, shape=(1, *spec.image_shape), dtype=np.uint8
                    )
                    for key in spec.image_keys
                },
            }
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self.observation_space.sample(), {}

    def step(self, action):
        return self.observation_space.sample(), 0.0, False, False, {}
