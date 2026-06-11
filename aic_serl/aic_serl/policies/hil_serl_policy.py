import os

from aic_model.policy import (
    GetObservationCallback,
    MoveRobotCallback,
    Policy,
    SendFeedbackCallback,
)
from aic_task_interfaces.msg import Task
from std_msgs.msg import String

from aic_serl.adapters import CartesianVelocityActionAdapter, ObservationAdapter
from aic_serl.demos.transition_recorder import make_hilserl_transition
from aic_serl.envs import AICRosGymEnv, AICRosGymEnvConfig
from aic_serl.policies.serl_policy_backend import HilSerlPolicyBackend


class HilSerlPolicy(Policy):
    """Deployment wrapper for a trained HIL-SERL checkpoint."""

    def __init__(self, parent_node):
        super().__init__(parent_node)
        self.observation_adapter = ObservationAdapter()
        self.action_adapter = CartesianVelocityActionAdapter()
        self.backend = HilSerlPolicyBackend.from_environment(action_dim=6)
        self.backend.load(self.get_logger())
        self.max_episode_steps = max(
            int(
                _ros_param(
                    parent_node,
                    "hilserl_max_episode_steps",
                    _env_int("AIC_SERL_MAX_EPISODE_STEPS", 300),
                )
            ),
            1,
        )
        self.control_hz = float(
            _ros_param(
                parent_node,
                "hilserl_control_hz",
                _env_float("AIC_SERL_CONTROL_HZ", 4.0),
            )
        )
        self.use_insertion_event_reward = _as_bool(
            _ros_param(
                parent_node,
                "hilserl_use_insertion_event_reward",
                _env_bool("AIC_SERL_USE_INSERTION_EVENT_REWARD", True),
            )
        )
        self._insertion_event = ""
        self._insertion_event_sub = None
        if self.use_insertion_event_reward and hasattr(
            parent_node,
            "create_subscription",
        ):
            self._insertion_event_sub = parent_node.create_subscription(
                String,
                "/scoring/insertion_event",
                self._on_insertion_event,
                10,
            )

    def insert_cable(
        self,
        task: Task,
        get_observation: GetObservationCallback,
        move_robot: MoveRobotCallback,
        send_feedback: SendFeedbackCallback,
    ) -> bool:
        self.get_logger().info(f"HilSerlPolicy received task: {task.id}")
        send_feedback("HIL-SERL closed-loop run started.")
        self._insertion_event = ""

        env = AICRosGymEnv(
            node=self._parent_node,
            config=AICRosGymEnvConfig(
                control_hz=self.control_hz,
                max_episode_steps=self.max_episode_steps,
            ),
            get_observation=get_observation,
            move_robot=move_robot,
            observation_adapter=self.observation_adapter,
            action_adapter=self.action_adapter,
            reward_fn=self._sparse_insertion_reward,
            success_fn=lambda _obs, _info: self._task_succeeded(task),
        )

        try:
            obs, _ = env.reset()
        except TimeoutError as exc:
            self.get_logger().error(str(exc))
            send_feedback(str(exc))
            return False

        task_success = False
        for step in range(self.max_episode_steps):
            prev_obs = obs
            action = self._sample_action(obs)
            try:
                obs, reward, terminated, truncated, info = env.step(action)
            except Exception as exc:
                self.get_logger().error(f"HIL-SERL step failed: {exc}")
                send_feedback(f"HIL-SERL step failed: {exc}")
                return False

            if not info.get("motion_update_sent", False):
                send_feedback("HIL-SERL loop failed to send a motion update.")
                return False

            transition = make_hilserl_transition(
                observation=prev_obs,
                action=action,
                next_observation=obs,
                reward=reward,
                done=terminated or truncated,
                info={
                    **info,
                    "task_id": task.id,
                    "truncated": bool(truncated),
                },
            )
            self.backend.insert_transition(transition)
            task_success = bool(terminated and reward > 0.0)
            self.get_logger().info(
                f"HIL-SERL step {step + 1}/{self.max_episode_steps}: "
                f"reward={reward:.3f}"
            )
            send_feedback(
                f"HIL-SERL step {step + 1}/{self.max_episode_steps}: "
                f"reward={reward:.3f}"
            )
            if terminated or truncated:
                break

        self.backend.send_stats(
            {
                "environment": {
                    "episode": {
                        "success": float(task_success),
                        "steps": step + 1,
                    }
                }
            }
        )
        if task_success:
            send_feedback("HIL-SERL reported task success.")
        else:
            send_feedback("HIL-SERL rollout completed.")
        return True

    def _sample_action(self, obs: dict):
        return self.backend.sample_action(obs)

    def _on_insertion_event(self, msg: String) -> None:
        self._insertion_event = msg.data

    def _task_succeeded(self, task: Task) -> bool:
        if not self._insertion_event:
            return False
        tokens = [token for token in self._insertion_event.split("/") if token]
        if len(tokens) < 2:
            return False
        return tokens[0] == task.target_module_name and tokens[1] == task.port_name

    @staticmethod
    def _sparse_insertion_reward(_obs: dict, info: dict) -> tuple[float, bool]:
        success = bool(info.get("success", False))
        return float(success), success


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return int(value) if value else default


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    return float(value) if value else default


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _ros_param(parent_node, name: str, default):
    if not all(
        hasattr(parent_node, attr)
        for attr in ("declare_parameter", "get_parameter")
    ):
        return default
    if hasattr(parent_node, "has_parameter") and parent_node.has_parameter(name):
        parameter = parent_node.get_parameter(name)
    else:
        parameter = parent_node.declare_parameter(name, default)
    return getattr(parameter, "value", default)
