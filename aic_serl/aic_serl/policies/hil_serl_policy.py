import os

from aic_model.policy import (
    GetObservationCallback,
    MoveRobotCallback,
    Policy,
    SendFeedbackCallback,
)
from aic_task_interfaces.msg import Task
from std_msgs.msg import String

from aic_serl.adapters import CartesianVelocityActionAdapter
from aic_serl.configs import make_cable_insertion_observation_adapter
from aic_serl.demos import GroundTruthCableInsertionExpert, GroundTruthExpertConfig
from aic_serl.demos.transition_recorder import make_hilserl_transition
from aic_serl.envs import AICRosGymEnv, AICRosGymEnvConfig
from aic_serl.policies.serl_policy_backend import HilSerlPolicyBackend


class HilSerlPolicy(Policy):
    """Deployment wrapper for a trained HIL-SERL checkpoint."""

    def __init__(self, parent_node):
        super().__init__(parent_node)
        self.observation_adapter = make_cable_insertion_observation_adapter()
        self.action_adapter = CartesianVelocityActionAdapter()
        self.backend = HilSerlPolicyBackend.from_environment(action_dim=3)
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
        self.use_cheatcode_approach = _as_bool(
            _ros_param(
                parent_node,
                "hilserl_use_cheatcode_approach",
                _env_bool("AIC_SERL_USE_CHEATCODE_APPROACH", True),
            )
        )
        self.approach_steps = max(
            int(
                _ros_param(
                    parent_node,
                    "hilserl_approach_steps",
                    _env_int("AIC_SERL_APPROACH_STEPS", 100),
                )
            ),
            0,
        )
        self.approach_control_hz = float(
            _ros_param(
                parent_node,
                "hilserl_approach_control_hz",
                _env_float("AIC_SERL_APPROACH_CONTROL_HZ", 20.0),
            )
        )
        self.approach_initial_z_offset = float(
            _ros_param(
                parent_node,
                "hilserl_approach_initial_z_offset",
                _env_float("AIC_SERL_APPROACH_INITIAL_Z_OFFSET", 0.2),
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

        if self.use_cheatcode_approach and self.approach_steps > 0:
            if not self._run_cheatcode_approach(
                task=task,
                move_robot=move_robot,
                send_feedback=send_feedback,
            ):
                return False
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
                    "cheatcode_approach_enabled": bool(
                        self.use_cheatcode_approach and self.approach_steps > 0
                    ),
                    "action_dim": int(action.shape[0]),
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

    def _run_cheatcode_approach(
        self,
        *,
        task: Task,
        move_robot: MoveRobotCallback,
        send_feedback: SendFeedbackCallback,
    ) -> bool:
        expert = GroundTruthCableInsertionExpert(
            tf_buffer=self._parent_node._tf_buffer,
            task=task,
            action_adapter=self.action_adapter,
            config=GroundTruthExpertConfig(
                approach_steps=self.approach_steps,
                control_hz=self.approach_control_hz,
                initial_z_offset=self.approach_initial_z_offset,
            ),
        )
        for frame in expert.required_frames:
            if not self._wait_for_tf("base_link", frame):
                send_feedback(f"Missing ground-truth TF frame: {frame}")
                return False

        send_feedback(
            "HIL-SERL CheatCode approach started: align pose above target, "
            "then explore xyz only."
        )
        for step in range(self.approach_steps):
            try:
                action, info = expert.sample_approach_action(step)
            except Exception as exc:
                self.get_logger().error(f"CheatCode approach failed: {exc}")
                send_feedback(f"CheatCode approach failed: {exc}")
                return False

            motion_update = self.action_adapter.to_motion_update(action, self.get_clock())
            motion_update_sent = move_robot(motion_update=motion_update)
            if motion_update_sent is False:
                send_feedback("CheatCode approach failed to send a motion update.")
                return False
            self._sleep_control_period(self.approach_control_hz)

            final_step = step + 1
            if final_step % 20 == 0 or final_step >= self.approach_steps:
                send_feedback(
                    f"CheatCode approach {final_step}/{self.approach_steps}: "
                    f"target_error={info['target_position_error']:.4f}"
                )
        return True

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

    def _wait_for_tf(
        self,
        target_frame: str,
        source_frame: str,
        timeout_sec: float = 10.0,
    ) -> bool:
        if not hasattr(self._parent_node, "_tf_buffer"):
            self.get_logger().error("Parent node has no TF buffer for CheatCode approach.")
            return False

        from rclpy.duration import Duration
        from rclpy.time import Time
        from tf2_ros import TransformException

        start = self.time_now()
        timeout = Duration(seconds=timeout_sec)
        attempt = 0
        while (self.time_now() - start) < timeout:
            try:
                self._parent_node._tf_buffer.lookup_transform(
                    target_frame,
                    source_frame,
                    Time(),
                )
                return True
            except TransformException:
                if attempt % 20 == 0:
                    self.get_logger().info(
                        f"Waiting for transform '{source_frame}' -> '{target_frame}' "
                        "with ground_truth:=true..."
                    )
                attempt += 1
                self.sleep_for(0.1)
        self.get_logger().error(
            f"Timed out waiting for transform '{source_frame}' -> '{target_frame}'."
        )
        return False

    def _sleep_control_period(self, control_hz: float) -> None:
        if control_hz <= 0.0:
            return
        self.sleep_for(1.0 / control_hz)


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
