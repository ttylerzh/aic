import gymnasium as gym
import numpy as np


class FakeAICEnv(gym.Env):
    """Space-only environment for learner-side agent construction."""

    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(6,), dtype=np.float32
        )
        self.observation_space = gym.spaces.Dict(
            {
                "state": gym.spaces.Box(-np.inf, np.inf, shape=(31,), dtype=np.float32),
                "left": gym.spaces.Box(0, 255, shape=(128, 128, 3), dtype=np.uint8),
                "center": gym.spaces.Box(0, 255, shape=(128, 128, 3), dtype=np.uint8),
                "right": gym.spaces.Box(0, 255, shape=(128, 128, 3), dtype=np.uint8),
            }
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self.observation_space.sample(), {}

    def step(self, action):
        return self.observation_space.sample(), 0.0, False, False, {}
