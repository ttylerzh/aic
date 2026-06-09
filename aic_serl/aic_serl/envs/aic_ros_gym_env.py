from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np

from aic_serl.adapters import (
    CartesianVelocityActionAdapter,
    ObservationAdapter,
)


@dataclass(frozen=True)
class AICRosGymEnvConfig:
    control_hz: float = 10.0
    max_episode_steps: int = 300


class AICRosGymEnv(gym.Env):
    """Gymnasium facade for online SERL training against the AIC ROS stack.

    This is intentionally a thin scaffold. The ROS subscriptions, spawning,
    reset policy, and reward implementation should be added behind this API so
    HIL-SERL's actor loop can stay close to the upstream version.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        node=None,
        config: AICRosGymEnvConfig | None = None,
        observation_adapter: ObservationAdapter | None = None,
        action_adapter: CartesianVelocityActionAdapter | None = None,
        reward_fn=None,
    ):
        super().__init__()
        self.node = node
        self.config = config or AICRosGymEnvConfig()
        self.observation_adapter = observation_adapter or ObservationAdapter()
        self.action_adapter = action_adapter or CartesianVelocityActionAdapter()
        self.reward_fn = reward_fn
        self._episode_steps = 0

        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(6,), dtype=np.float32
        )
        self.observation_space = gym.spaces.Dict(
            {
                "state": gym.spaces.Dict(
                    {
                        "tcp_pose": gym.spaces.Box(-np.inf, np.inf, shape=(7,)),
                        "tcp_vel": gym.spaces.Box(-np.inf, np.inf, shape=(6,)),
                        "tcp_force": gym.spaces.Box(-np.inf, np.inf, shape=(3,)),
                        "tcp_torque": gym.spaces.Box(-np.inf, np.inf, shape=(3,)),
                        "joint_pos": gym.spaces.Box(-np.inf, np.inf, shape=(6,)),
                        "tcp_error": gym.spaces.Box(-np.inf, np.inf, shape=(6,)),
                    }
                ),
                "images": gym.spaces.Dict(
                    {
                        "left": gym.spaces.Box(0, 255, shape=(0, 0, 3), dtype=np.uint8),
                        "center": gym.spaces.Box(
                            0, 255, shape=(0, 0, 3), dtype=np.uint8
                        ),
                        "right": gym.spaces.Box(
                            0, 255, shape=(0, 0, 3), dtype=np.uint8
                        ),
                    }
                ),
            }
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._episode_steps = 0
        raise NotImplementedError("Connect AIC reset/spawn and observation plumbing here.")

    def step(self, action):
        self._episode_steps += 1
        raise NotImplementedError("Connect AIC MotionUpdate publishing and reward here.")
