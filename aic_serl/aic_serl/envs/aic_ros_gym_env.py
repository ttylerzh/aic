from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable, Protocol

import gymnasium as gym
import numpy as np
from aic_control_interfaces.msg import JointMotionUpdate, MotionUpdate
from aic_model_interfaces.msg import Observation
from rclpy.duration import Duration

from aic_serl.adapters import (
    CartesianVelocityActionAdapter,
    ObservationAdapter,
)


class GetObservationCallback(Protocol):
    def __call__(self) -> Observation | None: ...


class MoveRobotCallback(Protocol):
    def __call__(
        self,
        motion_update: MotionUpdate | None = None,
        joint_motion_update: JointMotionUpdate | None = None,
    ) -> bool | None: ...


@dataclass(frozen=True)
class AICRosGymEnvConfig:
    control_hz: float = 10.0
    max_episode_steps: int = 300
    observation_timeout_sec: float = 5.0
    observation_poll_sec: float = 0.02


class AICRosGymEnv(gym.Env):
    """Gymnasium facade for online SERL training against the AIC ROS stack.

    This intentionally keeps ROS control and HIL-SERL transition formatting
    behind a small Gymnasium API. By default it does not infer task success;
    wire a task-specific success_fn/reward_fn here when a real online reward
    source is available.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        node=None,
        config: AICRosGymEnvConfig | None = None,
        get_observation: GetObservationCallback | None = None,
        move_robot: MoveRobotCallback | None = None,
        observation_adapter: ObservationAdapter | None = None,
        action_adapter: CartesianVelocityActionAdapter | None = None,
        reward_fn=None,
        success_fn: Callable[[dict, dict], bool] | None = None,
        motion_update_filter: Callable[[MotionUpdate, dict | None], MotionUpdate]
        | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ):
        super().__init__()
        self.node = node
        self.config = config or AICRosGymEnvConfig()
        self.get_observation = get_observation
        self.move_robot = move_robot
        self.observation_adapter = observation_adapter or ObservationAdapter()
        self.action_adapter = action_adapter or CartesianVelocityActionAdapter(
            tf_buffer=getattr(node, "_tf_buffer", None)
        )
        self.reward_fn = reward_fn
        self.success_fn = success_fn
        self.motion_update_filter = motion_update_filter
        self.sleep_fn = sleep_fn
        self._episode_steps = 0
        self._running_return = 0.0

        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(3,), dtype=np.float32
        )
        spec = self.observation_adapter.spec
        self.observation_space = gym.spaces.Dict(
            {
                "state": gym.spaces.Box(
                    -np.inf,
                    np.inf,
                    shape=(1, spec.state_dim),
                    dtype=np.float32,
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
        self._episode_steps = 0
        self._running_return = 0.0
        obs = self._read_serl_observation()
        return obs, {"episode_step": self._episode_steps}

    def step(self, action, motion_update_override: MotionUpdate | None = None):
        self._episode_steps += 1
        motion_update = motion_update_override
        if motion_update is None:
            motion_update = self.action_adapter.to_motion_update(
                action, self._get_clock()
            )
        motion_filter_info = {}
        if self.motion_update_filter is not None:
            motion_update = self.motion_update_filter(
                motion_update,
                info=motion_filter_info,
            )
        move_result = self._move_robot(motion_update)
        self._sleep_one_control_period()

        obs = self._read_serl_observation()
        info = {
            "episode_step": self._episode_steps,
            "motion_update_sent": bool(move_result is not False),
            "motion_update_frame_id": motion_update.header.frame_id,
            "motion_update_mode": int(motion_update.trajectory_generation_mode.mode),
            "motion_update_override": bool(motion_update_override is not None),
            **motion_filter_info,
        }
        if self.success_fn is not None:
            info["success"] = bool(self.success_fn(obs, info))

        reward, terminated = self._compute_reward(obs, info)
        self._running_return += reward
        truncated = (
            self._episode_steps >= self.config.max_episode_steps
            and not terminated
        )
        if terminated or truncated:
            info["episode"] = {
                "r": self._running_return,
                "l": self._episode_steps,
            }
        return obs, reward, terminated, truncated, info

    def _read_serl_observation(self) -> dict:
        if self.get_observation is None:
            raise RuntimeError("AICRosGymEnv requires a get_observation callback.")

        deadline = time.monotonic() + self.config.observation_timeout_sec
        observation = self.get_observation()
        while observation is None and time.monotonic() < deadline:
            self._sleep(self.config.observation_poll_sec)
            observation = self.get_observation()
        if observation is None:
            raise TimeoutError(
                f"No AIC observation received within "
                f"{self.config.observation_timeout_sec:.2f}s."
            )
        return self._add_obs_horizon(self.observation_adapter.to_serl_flat(observation))

    def _move_robot(self, motion_update: MotionUpdate) -> bool | None:
        if self.move_robot is None:
            raise RuntimeError("AICRosGymEnv requires a move_robot callback.")
        return self.move_robot(motion_update=motion_update)

    def _compute_reward(self, obs: dict, info: dict) -> tuple[float, bool]:
        if self.reward_fn is None:
            return 0.0, bool(info.get("success", False))

        reward_result = self.reward_fn(obs, info)
        if isinstance(reward_result, tuple):
            reward, terminated = reward_result
            return float(reward), bool(terminated)
        return float(reward_result), bool(info.get("success", False))

    def _sleep_one_control_period(self) -> None:
        if self.config.control_hz <= 0.0:
            return
        self._sleep(1.0 / self.config.control_hz)

    def _sleep(self, duration_sec: float) -> None:
        if duration_sec <= 0.0:
            return
        if self.sleep_fn is not None:
            self.sleep_fn(duration_sec)
            return
        if self.node is not None and hasattr(self.node, "get_clock"):
            self.node.get_clock().sleep_for(Duration(seconds=duration_sec))
            return
        time.sleep(duration_sec)

    def _get_clock(self):
        if self.node is not None and hasattr(self.node, "get_clock"):
            return self.node.get_clock()
        from rclpy.clock import Clock

        return Clock()

    @staticmethod
    def _add_obs_horizon(observation: dict) -> dict:
        result = {}
        for key, value in observation.items():
            array = np.asarray(value)
            if key == "state":
                result[key] = array[None] if array.ndim == 1 else array
            else:
                result[key] = array[None] if array.ndim == 3 else array
        return result
