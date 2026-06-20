import os
from dataclasses import replace

import numpy as np
from aic_control_interfaces.msg import MotionUpdate, TrajectoryGenerationMode
from aic_model.policy import (
    GetObservationCallback,
    MoveRobotCallback,
    Policy,
    SendFeedbackCallback,
)
from aic_task_interfaces.msg import Task
from geometry_msgs.msg import Pose, Vector3, Wrench
from std_msgs.msg import Header, String

from aic_serl.adapters import CartesianVelocityActionAdapter
from aic_serl.configs import (
    CableInsertionTrainConfig,
    make_cable_insertion_observation_adapter,
)
from aic_serl.demos import GroundTruthCableInsertionExpert, GroundTruthExpertConfig
from aic_serl.demos.transition_recorder import make_hilserl_transition
from aic_serl.envs import AICRosGymEnv, AICRosGymEnvConfig
from aic_serl.intervention import AutoExpertIntervention, AutoExpertInterventionConfig
from aic_serl.policies.serl_policy_backend import HilSerlPolicyBackend
from aic_serl.safety import WorkspaceSafetyLimiter


class HilSerlPolicy(Policy):
    """Deployment wrapper for a trained HIL-SERL checkpoint."""

    def __init__(self, parent_node):
        super().__init__(parent_node)
        self.train_config = CableInsertionTrainConfig()
        self.observation_adapter = make_cable_insertion_observation_adapter(
            self.train_config
        )
        self.action_adapter = CartesianVelocityActionAdapter(
            tf_buffer=getattr(parent_node, "_tf_buffer", None)
        )
        self.backend = HilSerlPolicyBackend.from_environment(
            action_dim=self.train_config.action_dim
        )
        self.backend.load(self.get_logger())
        self.max_episode_steps = max(
            int(
                _ros_param(
                    parent_node,
                    "hilserl_max_episode_steps",
                    _env_int(
                        "AIC_SERL_MAX_EPISODE_STEPS",
                        self.train_config.actor_max_episode_steps,
                    ),
                )
            ),
            1,
        )
        self.intervention_extra_steps = max(
            int(
                _ros_param(
                    parent_node,
                    "hilserl_intervention_extra_steps",
                    _env_int(
                        "AIC_SERL_INTERVENTION_EXTRA_STEPS",
                        self.train_config.intervention_extra_steps,
                    ),
                )
            ),
            0,
        )
        self.hard_episode_steps = self.max_episode_steps + self.intervention_extra_steps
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
        self.workspace_safety_enabled = _as_bool(
            _ros_param(
                parent_node,
                "hilserl_workspace_safety_enabled",
                self.train_config.workspace_safety_enabled,
            )
        )
        self.workspace_safety_low_offset = _as_float_tuple(
            _ros_param(
                parent_node,
                "hilserl_workspace_safety_low_offset",
                list(self.train_config.workspace_safety_low_offset),
            ),
            expected_len=3,
        )
        self.workspace_safety_high_offset = _as_float_tuple(
            _ros_param(
                parent_node,
                "hilserl_workspace_safety_high_offset",
                list(self.train_config.workspace_safety_high_offset),
            ),
            expected_len=3,
        )
        self.auto_intervention_config = AutoExpertInterventionConfig(
            enabled=_as_bool(
                _ros_param(
                    parent_node,
                    "hilserl_auto_intervention_enabled",
                    self.train_config.auto_intervention_enabled,
                )
            ),
            force_threshold=float(
                _ros_param(
                    parent_node,
                    "hilserl_auto_intervention_force_threshold",
                    self.train_config.auto_intervention_force_threshold,
                )
            ),
            force_delta_threshold=float(
                _ros_param(
                    parent_node,
                    "hilserl_auto_intervention_force_delta_threshold",
                    self.train_config.auto_intervention_force_delta_threshold,
                )
            ),
            force_baseline_steps=max(
                int(
                    _ros_param(
                        parent_node,
                        "hilserl_auto_intervention_force_baseline_steps",
                        self.train_config.auto_intervention_force_baseline_steps,
                    )
                ),
                0,
            ),
            no_z_progress_steps=max(
                int(
                    _ros_param(
                        parent_node,
                        "hilserl_auto_intervention_no_z_progress_steps",
                        self.train_config.auto_intervention_no_z_progress_steps,
                    )
                ),
                0,
            ),
            min_z_progress=float(
                _ros_param(
                    parent_node,
                    "hilserl_auto_intervention_min_z_progress",
                    self.train_config.auto_intervention_min_z_progress,
                )
            ),
            min_z_action=float(
                _ros_param(
                    parent_node,
                    "hilserl_auto_intervention_min_z_action",
                    self.train_config.auto_intervention_min_z_action,
                )
            ),
            timeout_step=max(
                int(
                    _ros_param(
                        parent_node,
                        "hilserl_auto_intervention_timeout_step",
                        self.train_config.auto_intervention_timeout_step,
                    )
                ),
                0,
            ),
            takeover_steps=max(
                int(
                    _ros_param(
                        parent_node,
                        "hilserl_auto_intervention_takeover_steps",
                        self.train_config.auto_intervention_takeover_steps,
                    )
                ),
                1,
            ),
            min_expert_action_norm=float(
                _ros_param(
                    parent_node,
                    "hilserl_auto_intervention_min_expert_action_norm",
                    self.train_config.auto_intervention_min_expert_action_norm,
                )
            ),
            full_takeover_probability=float(
                _ros_param(
                    parent_node,
                    "hilserl_auto_intervention_full_takeover_probability",
                    self.train_config.auto_intervention_full_takeover_probability,
                )
            ),
            recover_z_offset=float(
                _ros_param(
                    parent_node,
                    "hilserl_auto_intervention_recover_z_offset",
                    self.train_config.auto_intervention_recover_z_offset,
                )
            ),
            full_z_offset=float(
                _ros_param(
                    parent_node,
                    "hilserl_auto_intervention_full_z_offset",
                    self.train_config.auto_intervention_full_z_offset,
                )
            ),
            escape_enabled=_as_bool(
                _ros_param(
                    parent_node,
                    "hilserl_auto_intervention_escape_enabled",
                    self.train_config.auto_intervention_escape_enabled,
                )
            ),
            escape_distance=float(
                _ros_param(
                    parent_node,
                    "hilserl_auto_intervention_escape_distance",
                    self.train_config.auto_intervention_escape_distance,
                )
            ),
            escape_z_offset=float(
                _ros_param(
                    parent_node,
                    "hilserl_auto_intervention_escape_z_offset",
                    self.train_config.auto_intervention_escape_z_offset,
                )
            ),
            escape_tolerance=float(
                _ros_param(
                    parent_node,
                    "hilserl_auto_intervention_escape_tolerance",
                    self.train_config.auto_intervention_escape_tolerance,
                )
            ),
            escape_max_steps=max(
                int(
                    _ros_param(
                        parent_node,
                        "hilserl_auto_intervention_escape_max_steps",
                        self.train_config.auto_intervention_escape_max_steps,
                    )
                ),
                0,
            ),
            retract_steps=max(
                int(
                    _ros_param(
                        parent_node,
                        "hilserl_auto_intervention_retract_steps",
                        self.train_config.auto_intervention_retract_steps,
                    )
                ),
                0,
            ),
            retract_action=float(
                _ros_param(
                    parent_node,
                    "hilserl_auto_intervention_retract_action",
                    self.train_config.auto_intervention_retract_action,
                )
            ),
            lift_z_offset=float(
                _ros_param(
                    parent_node,
                    "hilserl_auto_intervention_lift_z_offset",
                    self.train_config.auto_intervention_lift_z_offset,
                )
            ),
            lift_min_raise=float(
                _ros_param(
                    parent_node,
                    "hilserl_auto_intervention_lift_min_raise",
                    self.train_config.auto_intervention_lift_min_raise,
                )
            ),
            lift_tolerance=float(
                _ros_param(
                    parent_node,
                    "hilserl_auto_intervention_lift_tolerance",
                    self.train_config.auto_intervention_lift_tolerance,
                )
            ),
            lift_max_steps=max(
                int(
                    _ros_param(
                        parent_node,
                        "hilserl_auto_intervention_lift_max_steps",
                        self.train_config.auto_intervention_lift_max_steps,
                    )
                ),
                1,
            ),
            lift_action=float(
                _ros_param(
                    parent_node,
                    "hilserl_auto_intervention_lift_action",
                    self.train_config.auto_intervention_lift_action,
                )
            ),
            align_steps=max(
                int(
                    _ros_param(
                        parent_node,
                        "hilserl_auto_intervention_align_steps",
                        self.train_config.auto_intervention_align_steps,
                    )
                ),
                0,
            ),
            align_tolerance=float(
                _ros_param(
                    parent_node,
                    "hilserl_auto_intervention_align_tolerance",
                    self.train_config.auto_intervention_align_tolerance,
                )
            ),
            full_insert_align_tolerance=float(
                _ros_param(
                    parent_node,
                    "hilserl_auto_intervention_full_insert_align_tolerance",
                    self.train_config.auto_intervention_full_insert_align_tolerance,
                )
            ),
            full_insert_max_steps=max(
                int(
                    _ros_param(
                        parent_node,
                        "hilserl_auto_intervention_full_insert_max_steps",
                        self.train_config.auto_intervention_full_insert_max_steps,
                    )
                ),
                0,
            ),
            full_hold_steps=max(
                int(
                    _ros_param(
                        parent_node,
                        "hilserl_auto_intervention_full_hold_steps",
                        self.train_config.auto_intervention_full_hold_steps,
                    )
                ),
                0,
            ),
        )
        self.auto_intervention_lift_position_stiffness = _as_float_tuple(
            _ros_param(
                parent_node,
                "hilserl_auto_intervention_lift_position_stiffness",
                list(self.train_config.auto_intervention_lift_position_stiffness),
            ),
            expected_len=6,
        )
        self.auto_intervention_lift_position_damping = _as_float_tuple(
            _ros_param(
                parent_node,
                "hilserl_auto_intervention_lift_position_damping",
                list(self.train_config.auto_intervention_lift_position_damping),
            ),
            expected_len=6,
        )
        self.auto_intervention_lift_wrench_feedback_gains = _as_float_tuple(
            _ros_param(
                parent_node,
                "hilserl_auto_intervention_lift_wrench_feedback_gains",
                list(self.train_config.auto_intervention_lift_wrench_feedback_gains),
            ),
            expected_len=6,
        )
        self.auto_intervention_expert_linear_gain = float(
            _ros_param(
                parent_node,
                "hilserl_auto_intervention_expert_linear_gain",
                self.train_config.auto_intervention_expert_linear_gain,
            )
        )
        self.auto_intervention_expert_z_step = float(
            _ros_param(
                parent_node,
                "hilserl_auto_intervention_expert_z_step",
                self.train_config.auto_intervention_expert_z_step,
            )
        )
        self.auto_intervention_expert_min_z_offset = float(
            _ros_param(
                parent_node,
                "hilserl_auto_intervention_expert_min_z_offset",
                self.train_config.auto_intervention_expert_min_z_offset,
            )
        )
        self.auto_intervention_full_takeover_warmup_episodes = max(
            int(
                _ros_param(
                    parent_node,
                    "hilserl_auto_intervention_full_takeover_warmup_episodes",
                    self.train_config.auto_intervention_full_takeover_warmup_episodes,
                )
            ),
            0,
        )
        self.auto_intervention_full_takeover_warmup_probability = float(
            _ros_param(
                parent_node,
                "hilserl_auto_intervention_full_takeover_warmup_probability",
                self.train_config.auto_intervention_full_takeover_warmup_probability,
            )
        )
        self._episode_count = 0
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
        episode_index = self._episode_count
        self._episode_count += 1
        workspace_limiter = self._make_workspace_safety_limiter(task)

        env = AICRosGymEnv(
            node=self._parent_node,
            config=AICRosGymEnvConfig(
                control_hz=self.control_hz,
                max_episode_steps=self.hard_episode_steps,
            ),
            get_observation=get_observation,
            move_robot=move_robot,
            observation_adapter=self.observation_adapter,
            action_adapter=self.action_adapter,
            reward_fn=self._sparse_insertion_reward,
            success_fn=lambda _obs, _info: self._task_succeeded(task),
            motion_update_filter=(
                workspace_limiter.filter_motion_update
                if workspace_limiter is not None
                else None
            ),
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
                workspace_limiter=workspace_limiter,
            ):
                return False
            try:
                obs, _ = env.reset()
            except TimeoutError as exc:
                self.get_logger().error(str(exc))
                send_feedback(str(exc))
                return False

        full_takeover_probability, full_takeover_warmup_active = (
            self._auto_intervention_full_takeover_probability(episode_index)
        )
        intervention = self._make_auto_intervention(
            task,
            full_takeover_probability=full_takeover_probability,
        )
        if intervention is not None:
            self.get_logger().info(
                "Auto expert intervention enabled: "
                f"force>={self.auto_intervention_config.force_threshold:.2f}, "
                f"force_delta>={self.auto_intervention_config.force_delta_threshold:.2f}, "
                f"force_baseline_steps={self.auto_intervention_config.force_baseline_steps}, "
                f"full_takeover_probability={full_takeover_probability:.2f}, "
                f"warmup_active={full_takeover_warmup_active}, "
                f"warmup_episodes="
                f"{self.auto_intervention_full_takeover_warmup_episodes}, "
                f"escape={self.auto_intervention_config.escape_enabled}, "
                f"escape_distance={self.auto_intervention_config.escape_distance:.3f}, "
                f"recover_z_offset={self.auto_intervention_config.recover_z_offset:.3f}, "
                f"full_z_offset={self.auto_intervention_config.full_z_offset:.3f}, "
                f"lift_z_offset={self.auto_intervention_config.lift_z_offset:.3f}, "
                f"lift_min_raise={self.auto_intervention_config.lift_min_raise:.3f}, "
                f"align_tolerance={self.auto_intervention_config.align_tolerance:.3f}, "
                "full_insert_align_tolerance="
                f"{self.auto_intervention_config.full_insert_align_tolerance:.3f}, "
                f"no_z_progress_steps={self.auto_intervention_config.no_z_progress_steps}, "
                f"timeout_step={self.auto_intervention_config.timeout_step}, "
                f"takeover_steps={self.auto_intervention_config.takeover_steps}"
            )
        self.get_logger().info(
            "HIL-SERL episode horizon: "
            f"soft={self.max_episode_steps}, "
            f"intervention_extra={self.intervention_extra_steps}, "
            f"hard={self.hard_episode_steps}"
        )
        if workspace_limiter is not None:
            self.get_logger().info(
                "HIL-SERL workspace safety enabled: "
                f"center={workspace_limiter.center_frame}, "
                f"low_offset={self.workspace_safety_low_offset}, "
                f"high_offset={self.workspace_safety_high_offset}"
            )

        task_success = False
        intervention_count = 0
        intervention_steps = 0
        policy_steps = 0
        intervention_reward = 0.0
        policy_reward = 0.0
        workspace_safety_clip_count = 0
        success_with_intervention = False
        success_without_intervention = False
        success_after_intervention = False
        last_reward_phase = ""
        last_reward_takeover_mode = ""
        takeover_mode_counts: dict[str, int] = {}
        intervention_phase_counts: dict[str, int] = {}
        already_intervened = False
        any_intervention = False
        executed_steps = 0
        ended_by_soft_horizon = False
        for step in range(self.hard_episode_steps):
            soft_horizon_reached = step >= self.max_episode_steps
            allow_new_takeover = not soft_horizon_reached
            if (
                soft_horizon_reached
                and (intervention is None or not intervention.active)
            ):
                ended_by_soft_horizon = True
                self.get_logger().info(
                    "HIL-SERL soft horizon reached with no active intervention; "
                    "ending rollout."
                )
                break

            prev_obs = obs
            policy_action = self._sample_action(obs)
            action = policy_action
            intervened = False
            intervention_info = {}
            if intervention is not None:
                action, intervened, intervention_info = intervention.maybe_replace(
                    obs=obs,
                    action=policy_action,
                    step=step,
                    success=self._task_succeeded(task),
                    allow_new_takeover=allow_new_takeover,
                )
                if intervened:
                    intervention_steps += 1
                    any_intervention = True
                    if not already_intervened:
                        intervention_count += 1
                        takeover_mode = str(
                            intervention_info.get(
                                "auto_intervention_takeover_mode",
                                "unknown",
                            )
                        )
                        takeover_mode_counts[takeover_mode] = (
                            takeover_mode_counts.get(takeover_mode, 0) + 1
                        )
                    already_intervened = True
                else:
                    already_intervened = False
            if intervened:
                phase = str(
                    intervention_info.get("auto_intervention_phase", "unknown")
                )
                intervention_phase_counts[phase] = (
                    intervention_phase_counts.get(phase, 0) + 1
                )
            else:
                policy_steps += 1
            motion_update_override = self._make_intervention_motion_update(
                intervention_info
            )
            if intervened:
                self._log_intervention_action(
                    step=step,
                    action=action,
                    info=intervention_info,
                )
            try:
                obs, reward, terminated, truncated, info = env.step(
                    action,
                    motion_update_override=motion_update_override,
                )
            except Exception as exc:
                self.get_logger().error(f"HIL-SERL step failed: {exc}")
                send_feedback(f"HIL-SERL step failed: {exc}")
                return False
            executed_steps = step + 1

            if not info.get("motion_update_sent", False):
                send_feedback("HIL-SERL loop failed to send a motion update.")
                return False
            if info.get("workspace_safety_clipped", False):
                workspace_safety_clip_count += 1
                self.get_logger().info(
                    "Workspace safety clipped motion update: "
                    f"mode={info.get('workspace_safety_mode')}, "
                    f"target={info.get('workspace_safety_target_xyz')}, "
                    f"clipped={info.get('workspace_safety_clipped_xyz')}"
                )

            if intervened:
                intervention_reward += float(reward)
            else:
                policy_reward += float(reward)
            if reward > 0.0 or bool(info.get("success", False)):
                last_reward_phase = str(
                    intervention_info.get("auto_intervention_phase", "policy")
                )
                last_reward_takeover_mode = str(
                    intervention_info.get("auto_intervention_takeover_mode", "")
                )

            intervention_active_after_step = (
                intervention is not None and intervention.active
            )
            soft_truncated = (
                not terminated
                and not truncated
                and step + 1 >= self.max_episode_steps
                and not intervention_active_after_step
            )
            transition_done = terminated or truncated or soft_truncated
            transition = make_hilserl_transition(
                observation=prev_obs,
                action=action,
                next_observation=obs,
                reward=reward,
                done=transition_done,
                info={
                    **info,
                    **intervention_info,
                    "task_id": task.id,
                    "cheatcode_approach_enabled": bool(
                        self.use_cheatcode_approach and self.approach_steps > 0
                    ),
                    "auto_intervention_enabled": bool(intervention is not None),
                    "auto_intervention": bool(intervened),
                    "action_dim": int(action.shape[0]),
                    "truncated": bool(truncated or soft_truncated),
                    "env_truncated": bool(truncated),
                    "soft_truncated": bool(soft_truncated),
                    "soft_horizon_steps": int(self.max_episode_steps),
                    "hard_horizon_steps": int(self.hard_episode_steps),
                    "soft_horizon_reached": bool(step + 1 >= self.max_episode_steps),
                    "hard_horizon_reached": bool(step + 1 >= self.hard_episode_steps),
                    "new_intervention_allowed": bool(allow_new_takeover),
                },
            )
            self.backend.insert_transition(transition, intervention=intervened)
            if terminated and reward > 0.0:
                task_success = True
                success_with_intervention = bool(any_intervention)
                success_without_intervention = not success_with_intervention
                success_after_intervention = bool(any_intervention and not intervened)
            horizon_text = (
                f"{step + 1}/{self.max_episode_steps}"
                if step + 1 <= self.max_episode_steps
                else f"{step + 1}/{self.max_episode_steps}+{self.intervention_extra_steps}"
            )
            self.get_logger().info(
                f"HIL-SERL step {horizon_text}: "
                f"reward={reward:.3f}, intervention={intervened}"
            )
            send_feedback(
                f"HIL-SERL step {horizon_text}: "
                f"reward={reward:.3f}, intervention={intervened}"
            )
            if soft_truncated:
                ended_by_soft_horizon = True
            if terminated or truncated or soft_truncated:
                break

        self.backend.send_stats(
            {
                "environment": {
                    "episode": {
                        "success": float(task_success),
                        "success_with_intervention": float(
                            success_with_intervention
                        ),
                        "success_without_intervention": float(
                            success_without_intervention
                        ),
                        "success_after_intervention": float(
                            success_after_intervention
                        ),
                        "steps": int(executed_steps),
                        "policy_steps": int(policy_steps),
                        "soft_horizon_steps": int(self.max_episode_steps),
                        "hard_horizon_steps": int(self.hard_episode_steps),
                        "ended_by_soft_horizon": float(ended_by_soft_horizon),
                        "intervention_count": int(intervention_count),
                        "intervention_steps": int(intervention_steps),
                        "intervention_fraction": (
                            float(intervention_steps / executed_steps)
                            if executed_steps > 0
                            else 0.0
                        ),
                        "policy_reward": float(policy_reward),
                        "intervention_reward": float(intervention_reward),
                        "workspace_safety_clip_count": int(
                            workspace_safety_clip_count
                        ),
                        "workspace_safety_clip_fraction": (
                            float(workspace_safety_clip_count / executed_steps)
                            if executed_steps > 0
                            else 0.0
                        ),
                        "last_reward_from_intervention": float(
                            last_reward_phase not in {"", "policy"}
                        ),
                        "last_reward_from_policy": float(
                            last_reward_phase == "policy"
                        ),
                        "last_reward_phase_escape": float(
                            last_reward_phase == "escape"
                        ),
                        "last_reward_phase_align": float(
                            last_reward_phase == "align"
                        ),
                        "last_reward_phase_insert": float(
                            last_reward_phase == "insert"
                        ),
                        "last_reward_phase_hold": float(
                            last_reward_phase == "hold"
                        ),
                        "last_reward_takeover_full": float(
                            last_reward_takeover_mode == "full"
                        ),
                        "last_reward_takeover_recover": float(
                            last_reward_takeover_mode == "recover"
                        ),
                        "full_takeover_probability": float(
                            full_takeover_probability
                        ),
                        "full_takeover_warmup_active": float(
                            full_takeover_warmup_active
                        ),
                        "full_takeover_warmup_episodes": int(
                            self.auto_intervention_full_takeover_warmup_episodes
                        ),
                        "takeover_mode_full_count": int(
                            takeover_mode_counts.get("full", 0)
                        ),
                        "takeover_mode_recover_count": int(
                            takeover_mode_counts.get("recover", 0)
                        ),
                        "phase_escape_steps": int(
                            intervention_phase_counts.get("escape", 0)
                        ),
                        "phase_align_steps": int(
                            intervention_phase_counts.get("align", 0)
                        ),
                        "phase_insert_steps": int(
                            intervention_phase_counts.get("insert", 0)
                        ),
                        "phase_hold_steps": int(
                            intervention_phase_counts.get("hold", 0)
                        ),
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

    def _auto_intervention_full_takeover_probability(
        self,
        episode_index: int,
    ) -> tuple[float, bool]:
        warmup_active = (
            self.auto_intervention_full_takeover_warmup_episodes > 0
            and episode_index
            < self.auto_intervention_full_takeover_warmup_episodes
        )
        if warmup_active:
            probability = self.auto_intervention_full_takeover_warmup_probability
        else:
            probability = self.auto_intervention_config.full_takeover_probability
        return float(np.clip(probability, 0.0, 1.0)), bool(warmup_active)

    def _make_workspace_safety_limiter(
        self,
        task: Task,
    ) -> WorkspaceSafetyLimiter | None:
        if not self.workspace_safety_enabled:
            return None
        if not hasattr(self._parent_node, "_tf_buffer"):
            self.get_logger().info(
                "Workspace safety disabled: parent node has no TF buffer."
            )
            return None

        center_frame = (
            f"task_board/{task.target_module_name}/{task.port_name}_link"
        )
        for frame in (center_frame, "gripper/tcp"):
            if not self._wait_for_tf("base_link", frame):
                self.get_logger().info(
                    f"Workspace safety disabled: missing TF frame {frame}."
                )
                return None

        return WorkspaceSafetyLimiter(
            tf_buffer=self._parent_node._tf_buffer,
            center_frame=center_frame,
            low_offset=self.workspace_safety_low_offset,
            high_offset=self.workspace_safety_high_offset,
            control_dt=(1.0 / self.control_hz if self.control_hz > 0.0 else 0.0),
            enabled=True,
        )

    def _make_auto_intervention(
        self,
        task: Task,
        *,
        full_takeover_probability: float,
    ) -> AutoExpertIntervention | None:
        if not self.auto_intervention_config.enabled:
            return None
        if not hasattr(self._parent_node, "_tf_buffer"):
            self.get_logger().info(
                "Auto expert intervention disabled: parent node has no TF buffer."
            )
            return None

        expert = GroundTruthCableInsertionExpert(
            tf_buffer=self._parent_node._tf_buffer,
            task=task,
            action_adapter=self.action_adapter,
            config=GroundTruthExpertConfig(
                approach_steps=0,
                control_hz=self.control_hz,
                initial_z_offset=self.auto_intervention_config.recover_z_offset,
                min_z_offset=self.auto_intervention_expert_min_z_offset,
                z_step=self.auto_intervention_expert_z_step,
                linear_gain=self.auto_intervention_expert_linear_gain,
            ),
        )
        for frame in expert.required_frames:
            if not self._wait_for_tf("base_link", frame):
                self.get_logger().info(
                    f"Auto expert intervention disabled: missing TF frame {frame}."
                )
                return None

        return AutoExpertIntervention(
            expert=expert,
            config=replace(
                self.auto_intervention_config,
                full_takeover_probability=float(full_takeover_probability),
            ),
            action_dim=self.train_config.action_dim,
        )

    def _make_intervention_motion_update(
        self,
        intervention_info: dict,
    ) -> MotionUpdate | None:
        if intervention_info.get("auto_intervention_use_position_escape", False):
            return self._make_xyz_position_motion_update(
                intervention_info,
                target_key="auto_intervention_target_tcp_xyz",
                active_key="auto_intervention_position_escape_active",
                error_key="auto_intervention_position_escape_error",
                motion_mode="position_escape",
            )
        if intervention_info.get("auto_intervention_use_position_align", False):
            return self._make_xyz_position_motion_update(
                intervention_info,
                target_key="auto_intervention_target_tcp_xyz",
                active_key="auto_intervention_position_align_active",
                error_key="auto_intervention_position_align_error",
                motion_mode="position_align",
            )
        if intervention_info.get("auto_intervention_use_position_lift", False):
            return self._make_position_lift_motion_update(intervention_info)
        return None

    def _make_xyz_position_motion_update(
        self,
        intervention_info: dict,
        *,
        target_key: str,
        active_key: str,
        error_key: str,
        motion_mode: str,
    ) -> MotionUpdate | None:
        target_tcp_xyz = intervention_info.get(target_key)
        if target_tcp_xyz is None:
            intervention_info[active_key] = False
            return None

        try:
            gripper_tf = self._parent_node._tf_buffer.lookup_transform(
                "base_link",
                "gripper/tcp",
                _tf_time(),
            ).transform
        except Exception as exc:
            intervention_info[error_key] = str(exc)
            intervention_info[active_key] = False
            return None

        pose = Pose()
        pose.position.x = float(target_tcp_xyz[0])
        pose.position.y = float(target_tcp_xyz[1])
        pose.position.z = float(target_tcp_xyz[2])
        pose.orientation = gripper_tf.rotation

        motion_update = self._make_base_position_motion_update(pose)
        intervention_info["auto_intervention_motion_mode"] = motion_mode
        intervention_info["auto_intervention_motion_frame_id"] = "base_link"
        intervention_info[active_key] = True
        return motion_update

    def _make_position_lift_motion_update(
        self,
        intervention_info: dict,
    ) -> MotionUpdate | None:

        target_tcp_z = intervention_info.get("auto_intervention_target_tcp_z")
        if target_tcp_z is None:
            intervention_info["auto_intervention_position_lift_active"] = False
            return None

        try:
            gripper_tf = self._parent_node._tf_buffer.lookup_transform(
                "base_link",
                "gripper/tcp",
                _tf_time(),
            ).transform
        except Exception as exc:
            intervention_info["auto_intervention_position_lift_error"] = str(exc)
            intervention_info["auto_intervention_position_lift_active"] = False
            return None

        pose = Pose()
        pose.position.x = float(gripper_tf.translation.x)
        pose.position.y = float(gripper_tf.translation.y)
        pose.position.z = float(target_tcp_z)
        pose.orientation = gripper_tf.rotation

        motion_update = self._make_base_position_motion_update(pose)
        intervention_info["auto_intervention_motion_mode"] = "position_lift"
        intervention_info["auto_intervention_motion_frame_id"] = "base_link"
        intervention_info["auto_intervention_position_lift_active"] = True
        return motion_update

    def _make_base_position_motion_update(self, pose: Pose) -> MotionUpdate:
        motion_update = MotionUpdate(
            header=Header(
                frame_id="base_link",
                stamp=self.get_clock().now().to_msg(),
            ),
            pose=pose,
            target_stiffness=np.diag(
                self.auto_intervention_lift_position_stiffness
            ).flatten(),
            target_damping=np.diag(
                self.auto_intervention_lift_position_damping
            ).flatten(),
            feedforward_wrench_at_tip=Wrench(
                force=Vector3(x=0.0, y=0.0, z=0.0),
                torque=Vector3(x=0.0, y=0.0, z=0.0),
            ),
            wrench_feedback_gains_at_tip=list(
                self.auto_intervention_lift_wrench_feedback_gains
            ),
            trajectory_generation_mode=TrajectoryGenerationMode(
                mode=TrajectoryGenerationMode.MODE_POSITION,
            ),
        )
        return motion_update

    def _log_intervention_action(self, *, step: int, action, info: dict) -> None:
        action_list = [float(x) for x in action.reshape(-1)]
        reason = info.get("auto_intervention_reason", "<unknown>")
        phase = info.get("auto_intervention_phase", "<unknown>")
        takeover_mode = info.get("auto_intervention_takeover_mode")
        motion_mode = info.get("auto_intervention_motion_mode")
        force_norm = info.get("force_norm", float("nan"))
        force_delta_norm = info.get("force_delta_norm")
        force_baseline_norm = info.get("force_baseline_norm")
        force_baseline_ready = info.get("force_baseline_ready")
        z_delta = info.get("z_delta", float("nan"))
        escape_error = info.get("auto_intervention_escape_xy_error")
        escape_timed_out = info.get("auto_intervention_escape_timed_out")
        position_escape_active = info.get("auto_intervention_position_escape_active")
        align_error = info.get("auto_intervention_align_error")
        align_xy_error = info.get("auto_intervention_align_xy_error")
        align_z_error = info.get("auto_intervention_align_z_error")
        align_timed_out = info.get("auto_intervention_align_timed_out")
        align_preserve_lift_height = info.get(
            "auto_intervention_align_preserve_lift_height"
        )
        position_align_active = info.get("auto_intervention_position_align_active")
        lift_error = info.get("auto_intervention_lift_z_error")
        lift_timed_out = info.get("auto_intervention_lift_timed_out")
        position_lift_active = info.get("auto_intervention_position_lift_active")
        force_text = ""
        if force_delta_norm is not None:
            force_text += f", force_delta_norm={float(force_delta_norm):.3f}"
        if force_baseline_norm is not None:
            force_text += f", force_baseline_norm={float(force_baseline_norm):.3f}"
        if force_baseline_ready is not None:
            force_text += f", force_baseline_ready={bool(force_baseline_ready)}"
        lift_text = ""
        if escape_error is not None:
            lift_text += f", escape_xy_error={float(escape_error):.4f}"
        if escape_timed_out is not None:
            lift_text += f", escape_timed_out={bool(escape_timed_out)}"
        if align_error is not None:
            lift_text += f", align_error={float(align_error):.4f}"
        if align_xy_error is not None:
            lift_text += f", align_xy_error={float(align_xy_error):.4f}"
        if align_z_error is not None:
            lift_text += f", align_z_error={float(align_z_error):.4f}"
        if align_timed_out is not None:
            lift_text += f", align_timed_out={bool(align_timed_out)}"
        if align_preserve_lift_height is not None:
            lift_text += (
                ", align_preserve_lift_height="
                f"{bool(align_preserve_lift_height)}"
            )
        if lift_error is not None:
            lift_text += f", lift_z_error={float(lift_error):.4f}"
        if lift_timed_out is not None:
            lift_text += f", lift_timed_out={bool(lift_timed_out)}"
        if info.get("auto_intervention_insert_steps_remaining") is not None:
            lift_text += (
                ", insert_steps_remaining="
                f"{int(info.get('auto_intervention_insert_steps_remaining'))}"
            )
        if info.get("auto_intervention_hold_steps_remaining") is not None:
            lift_text += (
                ", hold_steps_remaining="
                f"{int(info.get('auto_intervention_hold_steps_remaining'))}"
            )
        motion_text = ""
        if motion_mode:
            motion_text = f", motion_mode={motion_mode}"
        if position_escape_active is not None:
            motion_text += f", position_escape_active={bool(position_escape_active)}"
        if position_align_active is not None:
            motion_text += f", position_align_active={bool(position_align_active)}"
        if position_lift_active is not None:
            motion_text += f", position_lift_active={bool(position_lift_active)}"
        self.get_logger().info(
            f"Auto intervention step {step + 1}: reason={reason}, "
            f"mode={takeover_mode}, phase={phase}, "
            f"action={action_list}, force_norm={force_norm:.3f}, "
            f"z_delta={z_delta:.6f}{force_text}{lift_text}{motion_text}"
        )

    def _run_cheatcode_approach(
        self,
        *,
        task: Task,
        move_robot: MoveRobotCallback,
        send_feedback: SendFeedbackCallback,
        workspace_limiter: WorkspaceSafetyLimiter | None = None,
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
                pose, info = expert.sample_approach_pose(step)
            except Exception as exc:
                self.get_logger().error(f"CheatCode approach failed: {exc}")
                send_feedback(f"CheatCode approach failed: {exc}")
                return False

            motion_update = self.action_adapter.to_pose_motion_update(
                pose,
                self.get_clock(),
            )
            safety_info = {}
            if workspace_limiter is not None:
                motion_update = workspace_limiter.filter_motion_update(
                    motion_update,
                    info=safety_info,
                )
                if safety_info.get("workspace_safety_clipped", False):
                    self.get_logger().info(
                        "Workspace safety clipped CheatCode approach: "
                        f"target={safety_info.get('workspace_safety_target_xyz')}, "
                        f"clipped={safety_info.get('workspace_safety_clipped_xyz')}"
                    )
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


def _as_float_tuple(value, *, expected_len: int) -> tuple[float, ...]:
    if isinstance(value, str):
        parts = [part.strip() for part in value.split(",") if part.strip()]
        value = parts

    result = tuple(float(item) for item in value)
    if len(result) != expected_len:
        raise ValueError(
            f"Expected {expected_len} values, got {len(result)} from {value!r}"
        )
    return result


def _tf_time():
    from rclpy.time import Time

    return Time()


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
