from __future__ import annotations

import os
from pathlib import Path
import time

import numpy as np
from aic_model.policy import (
    GetObservationCallback,
    MoveRobotCallback,
    Policy,
    SendFeedbackCallback,
)
from aic_task_interfaces.msg import Task
from rclpy.duration import Duration
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import TransformException

from aic_serl.adapters import CartesianVelocityActionAdapter
from aic_serl.configs import make_cable_insertion_observation_adapter
from aic_serl.demos import (
    GroundTruthCableInsertionExpert,
    GroundTruthExpertConfig,
    HilSerlDemoRecorder,
)


class CheatCodeDemoRecorderPolicy(Policy):
    """Records HIL-SERL-format offline demos from ground-truth TF actions."""

    def __init__(self, parent_node):
        super().__init__(parent_node)
        self.observation_adapter = make_cable_insertion_observation_adapter()
        self.action_adapter = CartesianVelocityActionAdapter(
            tf_buffer=getattr(parent_node, "_tf_buffer", None)
        )
        self.output_dir = Path(
            _ros_param(
                parent_node,
                "demo_dir",
                os.environ.get("AIC_SERL_DEMO_DIR", "data/demos"),
            )
        )
        self.exp_name = str(
            _ros_param(
                parent_node,
                "demo_exp_name",
                os.environ.get("AIC_SERL_DEMO_EXP_NAME", "cable_insertion"),
            )
        )
        self.save_failed = _as_bool(
            _ros_param(
                parent_node,
                "demo_save_failed",
                _env_bool("AIC_SERL_DEMO_SAVE_FAILED", default=False),
            )
        )
        self.observation_timeout_sec = float(
            _ros_param(
                parent_node,
                "obs_timeout_sec",
                _env_float("AIC_SERL_OBS_TIMEOUT_SEC", 5.0),
            )
        )
        self.observation_poll_sec = float(
            _ros_param(
                parent_node,
                "obs_poll_sec",
                _env_float("AIC_SERL_OBS_POLL_SEC", 0.02),
            )
        )
        self.use_insertion_event_success = _as_bool(
            _ros_param(
                parent_node,
                "demo_use_insertion_event_success",
                _env_bool("AIC_SERL_DEMO_USE_INSERTION_EVENT_SUCCESS", True),
            )
        )
        self.success_hold_sec = max(
            float(
                _ros_param(
                    parent_node,
                    "demo_success_hold_sec",
                    _env_float("AIC_SERL_DEMO_SUCCESS_HOLD_SEC", 2.0),
                )
            ),
            0.0,
        )
        self.expert_config = GroundTruthExpertConfig(
            max_steps=int(
                _ros_param(
                    parent_node,
                    "demo_max_steps",
                    _env_int("AIC_SERL_DEMO_MAX_STEPS", 600),
                )
            ),
            approach_steps=int(
                _ros_param(
                    parent_node,
                    "demo_approach_steps",
                    _env_int("AIC_SERL_DEMO_APPROACH_STEPS", 100),
                )
            ),
            control_hz=float(
                _ros_param(
                    parent_node,
                    "demo_control_hz",
                    _env_float("AIC_SERL_DEMO_CONTROL_HZ", 20.0),
                )
            ),
            success_distance=float(
                _ros_param(
                    parent_node,
                    "demo_success_distance",
                    _env_float("AIC_SERL_DEMO_SUCCESS_DISTANCE", 0.0),
                )
            ),
        )
        self.use_internal_success = self.expert_config.success_distance > 0.0
        self._insertion_event = ""
        self._insertion_event_sub = None
        if self.use_insertion_event_success and hasattr(
            parent_node,
            "create_subscription",
        ):
            self._insertion_event_sub = parent_node.create_subscription(
                String,
                "/scoring/insertion_event",
                self._on_insertion_event,
                10,
            )
        self.get_logger().info(
            "CheatCode demo recorder config: "
            f"demo_dir={self.output_dir}, exp_name={self.exp_name}, "
            f"save_failed={self.save_failed}, max_steps={self.expert_config.max_steps}, "
            f"approach_steps={self.expert_config.approach_steps}, "
            f"event_success={self.use_insertion_event_success}, "
            f"success_hold_sec={self.success_hold_sec}, "
            f"internal_success={self.use_internal_success}"
        )

    def insert_cable(
        self,
        task: Task,
        get_observation: GetObservationCallback,
        move_robot: MoveRobotCallback,
        send_feedback: SendFeedbackCallback,
    ) -> bool:
        self.get_logger().info(f"Recording ground-truth demo for task: {task.id}")
        self._insertion_event = ""

        expert = GroundTruthCableInsertionExpert(
            tf_buffer=self._parent_node._tf_buffer,
            task=task,
            action_adapter=self.action_adapter,
            config=self.expert_config,
        )
        if not self._wait_for_required_frames(expert, send_feedback):
            return False

        if not self._run_unrecorded_approach(
            expert=expert,
            move_robot=move_robot,
            send_feedback=send_feedback,
        ):
            return False

        try:
            obs = self._read_observation(get_observation)
        except TimeoutError as exc:
            self.get_logger().error(str(exc))
            send_feedback(str(exc))
            return False

        recorder = HilSerlDemoRecorder(
            output_dir=self.output_dir,
            exp_name=self.exp_name,
        )
        success = False
        final_step = 0
        hold_steps = int(round(self.success_hold_sec * self.expert_config.control_hz))
        hold_steps_remaining = hold_steps
        holding_for_event = False

        for step in range(self.expert_config.max_steps):
            final_step = step + 1
            if holding_for_event:
                expert_action = np.zeros(3, dtype=np.float32)
                expert_info = {
                    "expert": "ground_truth_cheat_code_hold",
                    "recorded_phase": "hold_for_insertion_event",
                    "plug_port_distance": float("nan"),
                    "target_position_error": float("nan"),
                }
            else:
                try:
                    expert_action, expert_info = expert.sample_insertion_action()
                except TransformException as exc:
                    self._log_warn(f"TF lookup failed during demo recording: {exc}")
                    self.sleep_for(self.observation_poll_sec)
                    continue

            action = expert_action[:3]
            motion_update = self.action_adapter.to_motion_update(action, self.get_clock())
            motion_update_sent = move_robot(motion_update=motion_update)
            self._sleep_control_period()

            try:
                next_obs = self._read_observation(get_observation)
            except TimeoutError as exc:
                self.get_logger().error(str(exc))
                send_feedback(str(exc))
                return False

            if self.use_insertion_event_success:
                success = self._task_succeeded(task)
            elif self.use_internal_success:
                try:
                    success = expert.succeeded()
                except TransformException:
                    success = False
            descent_finished = expert.finished_descent()
            if descent_finished and self.use_insertion_event_success and not success:
                holding_for_event = True
            done = (
                success
                or (
                    descent_finished
                    and (
                        not self.use_insertion_event_success
                        or hold_steps_remaining <= 0
                    )
                )
                or final_step >= self.expert_config.max_steps
            )
            if holding_for_event and not success:
                hold_steps_remaining -= 1
            info = {
                **expert_info,
                "task_id": task.id,
                "episode_step": final_step,
                "pre_record_approach_steps": int(self.expert_config.approach_steps),
                "recorded_phase": expert_info.get("recorded_phase", "insertion"),
                "insertion_event": self._insertion_event,
                "event_success_enabled": bool(self.use_insertion_event_success),
                "success_hold_steps_remaining": int(max(hold_steps_remaining, 0)),
                "motion_update_sent": bool(motion_update_sent is not False),
                "success": bool(success),
                "succeed": bool(success),
                "internal_success_enabled": bool(self.use_internal_success),
                "truncated": bool(done and not success),
            }
            recorder.append(
                observation=obs,
                action=action,
                next_observation=next_obs,
                reward=1.0 if success else 0.0,
                done=done,
                info=info,
            )
            obs = next_obs

            if final_step % 20 == 0 or done:
                if self.use_insertion_event_success:
                    send_feedback(
                        f"Recorded {final_step} demo steps; "
                        f"event_success={success}; "
                        f"event={self._insertion_event or '<none>'}"
                    )
                elif self.use_internal_success:
                    send_feedback(
                        f"Recorded {final_step} demo steps; "
                        f"success={success}; "
                        f"distance={expert_info['plug_port_distance']:.4f}"
                    )
                else:
                    send_feedback(
                        f"Recorded {final_step} demo steps; "
                        "internal success disabled; "
                        f"distance={expert_info['plug_port_distance']:.4f}"
                    )
            if done:
                break

        should_save = bool(recorder.transitions) and (
            not (self.use_insertion_event_success or self.use_internal_success)
            or success
            or self.save_failed
        )
        if should_save:
            path = recorder.save()
            message = (
                f"Saved {len(recorder.transitions)} HIL-SERL demo transitions to {path}"
            )
            self.get_logger().info(message)
            send_feedback(message)
        else:
            message = (
                "Ground-truth demo did not reach success; no demo pickle was saved. "
                "Set -p demo_save_failed:=true or AIC_SERL_DEMO_SAVE_FAILED=1 "
                "to keep failed trajectories."
            )
            self._log_warn(message)
            send_feedback(message)
        if self.use_insertion_event_success or self.use_internal_success:
            return bool(success)
        return bool(recorder.transitions)

    def _run_unrecorded_approach(
        self,
        *,
        expert: GroundTruthCableInsertionExpert,
        move_robot: MoveRobotCallback,
        send_feedback: SendFeedbackCallback,
    ) -> bool:
        if self.expert_config.approach_steps <= 0:
            return True

        send_feedback(
            "CheatCode approach started before demo recording; "
            "approach transitions will not be saved."
        )
        for step in range(self.expert_config.approach_steps):
            final_step = step + 1
            try:
                pose, expert_info = expert.sample_approach_pose(step)
            except TransformException as exc:
                self._log_warn(f"TF lookup failed during demo approach: {exc}")
                self.sleep_for(self.observation_poll_sec)
                continue

            motion_update = self.action_adapter.to_pose_motion_update(
                pose,
                self.get_clock(),
            )
            motion_update_sent = move_robot(motion_update=motion_update)
            if motion_update_sent is False:
                send_feedback("CheatCode approach failed to send a motion update.")
                return False
            self._sleep_control_period()

            if final_step % 20 == 0 or final_step >= self.expert_config.approach_steps:
                send_feedback(
                    f"CheatCode pre-record approach "
                    f"{final_step}/{self.expert_config.approach_steps}: "
                    f"target_error={expert_info['target_position_error']:.4f}"
                )

        send_feedback("Demo recording will start from the aligned pose above target.")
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

    def _wait_for_required_frames(
        self,
        expert: GroundTruthCableInsertionExpert,
        send_feedback: SendFeedbackCallback,
    ) -> bool:
        for frame in expert.required_frames:
            if not self._wait_for_tf("base_link", frame):
                send_feedback(f"Missing ground-truth TF frame: {frame}")
                return False
        return True

    def _wait_for_tf(
        self,
        target_frame: str,
        source_frame: str,
        timeout_sec: float = 10.0,
    ) -> bool:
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
            f"Transform '{source_frame}' not available after {timeout_sec}s"
        )
        return False

    def _read_observation(self, get_observation: GetObservationCallback) -> dict:
        deadline = time.monotonic() + self.observation_timeout_sec
        observation = get_observation()
        while observation is None and time.monotonic() < deadline:
            self.sleep_for(self.observation_poll_sec)
            observation = get_observation()
        if observation is None:
            raise TimeoutError(
                f"No AIC observation received within "
                f"{self.observation_timeout_sec:.2f}s."
            )
        return self.observation_adapter.to_serl_flat(observation)

    def _sleep_control_period(self) -> None:
        if self.expert_config.control_hz <= 0.0:
            return
        self.sleep_for(1.0 / self.expert_config.control_hz)

    def _log_warn(self, message: str) -> None:
        logger = self.get_logger()
        if hasattr(logger, "warn"):
            logger.warn(message)
        else:
            logger.warning(message)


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
    return _as_bool(value)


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


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes", "on"}
    return bool(value)
