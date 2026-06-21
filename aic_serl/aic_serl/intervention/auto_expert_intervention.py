from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from aic_serl.demos.ground_truth_expert import (
    _geometry_quat_to_wxyz,
    _quat_to_matrix,
)


@dataclass(frozen=True)
class AutoExpertInterventionConfig:
    """Rule thresholds for automatic online expert takeovers."""

    enabled: bool = True
    force_threshold: float = 0.0
    force_delta_threshold: float = 8.0
    force_baseline_steps: int = 8
    no_z_progress_steps: int = 8
    min_z_progress: float = 0.0002
    min_z_action: float = 0.2
    timeout_step: int = 80
    takeover_steps: int = 8
    min_expert_action_norm: float = 0.15
    full_takeover_probability: float = 0.8
    recover_z_offset: float = 0.2
    full_z_offset: float = 0.2
    escape_enabled: bool = True
    escape_distance: float = 0.04
    escape_z_offset: float = 0.015
    escape_tolerance: float = 0.006
    escape_max_steps: int = 24
    retract_steps: int = 8
    retract_action: float = 0.35
    lift_z_offset: float = 0.16
    lift_min_raise: float = 0.10
    lift_tolerance: float = 0.005
    lift_max_steps: int = 40
    lift_action: float = 0.7
    align_steps: int = 24
    align_tolerance: float = 0.006
    full_insert_align_tolerance: float = 0.01
    full_insert_max_steps: int = 120
    full_hold_steps: int = 8


class AutoExpertIntervention:
    """Replaces risky/stalled policy actions with ground-truth expert actions."""

    TCP_Z_INDEX = 2
    TCP_FORCE_SLICE = slice(12, 15)

    def __init__(
        self,
        *,
        expert,
        config: AutoExpertInterventionConfig | None = None,
        action_dim: int = 3,
    ):
        self.expert = expert
        self.config = config or AutoExpertInterventionConfig()
        self.action_dim = action_dim
        self._last_tcp_z: float | None = None
        self._last_z_action = 0.0
        self._no_z_progress_count = 0
        self._current_step = 0
        self._next_timeout_step = max(int(self.config.timeout_step), 0)
        self._takeover_steps_remaining = 0
        self._retract_steps_remaining = 0
        self._recovery_phase = ""
        self._recovery_phase_steps_remaining = 0
        self._takeover_mode = ""
        self._last_reason = ""
        self._force_baseline: np.ndarray | None = None
        self._force_baseline_count = 0
        self._escape_target_tcp_xyz: np.ndarray | None = None
        self._lift_target_tcp_z: float | None = None
        self._insert_steps_remaining = 0
        self._hold_steps_remaining = 0
        self._escape_completed = False

    def maybe_replace(
        self,
        *,
        obs: dict,
        action: np.ndarray,
        step: int,
        success: bool = False,
        allow_new_takeover: bool = True,
    ) -> tuple[np.ndarray, bool, dict[str, Any]]:
        """Return either the policy action or an expert action.

        The rules are evaluated on the pre-step observation and policy action.
        If a rule fires, a short expert burst is used so the intervention has
        enough duration to produce a meaningful transition sequence.
        """

        policy_action = np.asarray(action, dtype=np.float32).reshape(-1)
        self._current_step = int(step)
        info = self._measure(obs=obs, action=policy_action)
        info["auto_intervention_enabled"] = bool(self.config.enabled)
        if not self.config.enabled or success:
            self._update_progress_counter(info)
            return policy_action, False, info

        if self.active:
            self._update_progress_counter(info)
            info["no_z_progress_count"] = int(self._no_z_progress_count)
            reason = ""
        elif not allow_new_takeover:
            self._update_progress_counter(info)
            info["no_z_progress_count"] = int(self._no_z_progress_count)
            reason = ""
        else:
            reason = self._trigger_reason(info=info, step=step, success=success)
        if reason:
            self._last_reason = reason
            self._start_takeover()

        if (
            self._takeover_steps_remaining <= 0
            and self._retract_steps_remaining <= 0
            and not self._recovery_phase
        ):
            return policy_action, False, info

        if self._recovery_phase:
            expert_action, expert_info = self._sample_recovery_action()
            if expert_info.get("auto_intervention_skip_action", False):
                info.update(expert_info)
                return policy_action, False, info
        elif self._retract_steps_remaining > 0:
            expert_action, expert_info = self._sample_retract_action()
            self._retract_steps_remaining -= 1
        else:
            expert_action, expert_info = self._sample_expert_action()
            if expert_action is None:
                info.update(expert_info)
                return policy_action, False, info
            self._takeover_steps_remaining -= 1

        info.update(expert_info)
        info.update(
            {
                "auto_intervention": True,
                "auto_intervention_reason": self._last_reason,
                "auto_intervention_takeover_mode": self._takeover_mode,
                "auto_intervention_steps_remaining": int(
                    self._takeover_steps_remaining
                ),
                "auto_intervention_retract_steps_remaining": int(
                    self._retract_steps_remaining
                ),
                "auto_intervention_recovery_phase": self._recovery_phase,
                "auto_intervention_recovery_phase_steps_remaining": int(
                    self._recovery_phase_steps_remaining
                ),
                "auto_intervention_insert_steps_remaining": int(
                    self._insert_steps_remaining
                ),
                "auto_intervention_hold_steps_remaining": int(
                    self._hold_steps_remaining
                ),
                "policy_action": policy_action.astype(np.float32, copy=True),
            }
        )
        return expert_action, True, info

    @property
    def active(self) -> bool:
        return (
            self._takeover_steps_remaining > 0
            or self._retract_steps_remaining > 0
            or bool(self._recovery_phase)
            or self._insert_steps_remaining > 0
            or self._hold_steps_remaining > 0
        )

    def _measure(self, *, obs: dict, action: np.ndarray) -> dict[str, Any]:
        state = np.asarray(obs.get("state", []), dtype=np.float32).reshape(-1)
        tcp_z = _safe_float(state, self.TCP_Z_INDEX)
        force_norm = 0.0
        force_xyz = np.zeros(3, dtype=np.float32)
        if state.shape[0] >= self.TCP_FORCE_SLICE.stop:
            force_xyz = state[self.TCP_FORCE_SLICE].astype(np.float32, copy=True)
            force_norm = float(np.linalg.norm(force_xyz))

        force_delta_norm = None
        if self._force_baseline is not None:
            force_delta_norm = float(np.linalg.norm(force_xyz - self._force_baseline))

        z_action = float(action[2]) if action.shape[0] >= 3 else 0.0
        z_delta = 0.0
        if self._last_tcp_z is not None and tcp_z is not None:
            z_delta = float(tcp_z - self._last_tcp_z)

        return {
            "tcp_z": tcp_z,
            "force_xyz": force_xyz.tolist(),
            "force_norm": force_norm,
            "force_delta_norm": force_delta_norm,
            "force_baseline_norm": (
                None
                if self._force_baseline is None
                else float(np.linalg.norm(self._force_baseline))
            ),
            "force_baseline_count": int(self._force_baseline_count),
            "force_baseline_ready": self._force_baseline_ready(),
            "z_action": z_action,
            "last_z_action": float(self._last_z_action),
            "z_delta": z_delta,
            "no_z_progress_count": int(self._no_z_progress_count),
            "next_timeout_step": int(self._next_timeout_step),
        }

    def _trigger_reason(
        self,
        *,
        info: dict[str, Any],
        step: int,
        success: bool,
    ) -> str:
        self._update_force_baseline(info)
        self._update_progress_counter(info)
        info["no_z_progress_count"] = int(self._no_z_progress_count)

        if (
            self.config.force_delta_threshold > 0.0
            and self._force_baseline_ready()
            and info["force_delta_norm"] is not None
            and info["force_delta_norm"] >= self.config.force_delta_threshold
        ):
            return "force_delta_threshold"

        if (
            self.config.force_threshold > 0.0
            and self._force_baseline_ready()
            and info["force_norm"] >= self.config.force_threshold
        ):
            return "force_threshold"

        if (
            self.config.no_z_progress_steps > 0
            and self._no_z_progress_count >= self.config.no_z_progress_steps
        ):
            return "no_z_progress"

        if (
            self.config.timeout_step > 0
            and step + 1 >= self._next_timeout_step
            and not success
        ):
            return "timeout_without_success"

        return ""

    def _update_force_baseline(self, info: dict[str, Any]) -> None:
        if self.config.force_baseline_steps <= 0 or self._force_baseline_ready():
            return

        force_xyz = np.asarray(info.get("force_xyz", []), dtype=np.float32)
        if force_xyz.shape != (3,) or not np.all(np.isfinite(force_xyz)):
            return

        if self._force_baseline is None:
            self._force_baseline = np.zeros(3, dtype=np.float32)
        count = float(self._force_baseline_count)
        self._force_baseline = (
            self._force_baseline * count + force_xyz
        ) / (count + 1.0)
        self._force_baseline_count += 1

        info["force_delta_norm"] = float(np.linalg.norm(force_xyz - self._force_baseline))
        info["force_baseline_norm"] = float(np.linalg.norm(self._force_baseline))
        info["force_baseline_count"] = int(self._force_baseline_count)
        info["force_baseline_ready"] = self._force_baseline_ready()

    def _force_baseline_ready(self) -> bool:
        return self._force_baseline_count >= max(
            int(self.config.force_baseline_steps),
            0,
        )

    def _update_progress_counter(self, info: dict[str, Any]) -> None:
        tcp_z = info.get("tcp_z")
        last_z_action = float(info.get("last_z_action", 0.0))
        z_delta = float(info.get("z_delta", 0.0))

        should_track = (
            tcp_z is not None
            and self._last_tcp_z is not None
            and abs(last_z_action) >= self.config.min_z_action
        )
        if should_track and abs(z_delta) < self.config.min_z_progress:
            self._no_z_progress_count += 1
        else:
            self._no_z_progress_count = 0

        if tcp_z is not None:
            self._last_tcp_z = float(tcp_z)
        self._last_z_action = float(info.get("z_action", 0.0))

    def _sample_expert_action(self) -> tuple[np.ndarray | None, dict[str, Any]]:
        try:
            action, expert_info = self.expert.sample_insertion_action()
        except Exception as exc:
            return None, {
                "auto_intervention": False,
                "auto_intervention_error": str(exc),
                "auto_intervention_reason": self._last_reason,
            }

        action = np.asarray(action, dtype=np.float32).reshape(-1)[: self.action_dim]
        action = self._ensure_visible_expert_action(action)
        return np.clip(action, -1.0, 1.0), {
            "auto_intervention_expert": expert_info.get("expert", "ground_truth"),
            "auto_intervention_phase": "expert",
            "auto_intervention_expert_info": expert_info,
            "auto_intervention_action": action.astype(np.float32, copy=True),
        }

    def _sample_retract_action(self) -> tuple[np.ndarray, dict[str, Any]]:
        action = self._base_up_retract_action()
        return action, {
            "auto_intervention_expert": "rule_based_retract",
            "auto_intervention_phase": "retract",
            "auto_intervention_action": action.astype(np.float32, copy=True),
        }

    def _base_up_retract_action(self) -> np.ndarray:
        return self._base_up_action(self.config.retract_action)

    def _base_up_action(self, normalized_action: float) -> np.ndarray:
        return self._base_xyz_action([0.0, 0.0, normalized_action])

    def _base_error_action(self, linear_error_base: np.ndarray) -> np.ndarray:
        action_adapter = getattr(self.expert, "action_adapter", None)
        linear_scale = max(float(getattr(action_adapter, "linear_scale", 1.0)), 1e-6)
        return self._base_xyz_action(np.asarray(linear_error_base) / linear_scale)

    def _base_xyz_action(self, normalized_base_action) -> np.ndarray:
        action = np.zeros(self.action_dim, dtype=np.float32)
        if action.size < 3:
            return action

        base_action = np.asarray(normalized_base_action, dtype=np.float64).reshape(-1)[:3]
        if base_action.shape[0] != 3:
            return action
        base_action = np.clip(base_action, -1.0, 1.0)
        action_adapter = getattr(self.expert, "action_adapter", None)
        frame_id = getattr(action_adapter, "frame_id", "")
        if frame_id == "gripper/tcp":
            try:
                gripper_tf = self.expert._lookup_transform(
                    "base_link",
                    "gripper/tcp",
                ).transform
                q_gripper = _geometry_quat_to_wxyz(gripper_tf.rotation)
                rotation_base_from_tcp = _quat_to_matrix(q_gripper)
                base_action = rotation_base_from_tcp.T @ base_action
            except Exception:
                pass

        action[:3] = np.clip(base_action, -1.0, 1.0).astype(np.float32)
        return action

    def _start_takeover(self) -> None:
        self._reset_expert_for_takeover()
        self._takeover_mode = self._sample_takeover_mode()
        self._takeover_steps_remaining = max(int(self.config.takeover_steps), 1)
        self._insert_steps_remaining = max(int(self.config.full_insert_max_steps), 0)
        self._hold_steps_remaining = max(int(self.config.full_hold_steps), 0)
        self._start_recovery_sequence()

    def _reset_expert_for_takeover(self) -> None:
        expert_config = getattr(self.expert, "config", None)
        if hasattr(self.expert, "_z_offset") and expert_config is not None:
            self.expert._z_offset = float(getattr(expert_config, "initial_z_offset", 0.0))
        if hasattr(self.expert, "_tip_x_error_integrator"):
            self.expert._tip_x_error_integrator = 0.0
        if hasattr(self.expert, "_tip_y_error_integrator"):
            self.expert._tip_y_error_integrator = 0.0

    def _sample_takeover_mode(self) -> str:
        full_probability = float(np.clip(self.config.full_takeover_probability, 0.0, 1.0))
        if np.random.random() < full_probability:
            return "full"
        return "recover"

    def _start_recovery_sequence(self) -> None:
        if (
            self.config.escape_enabled
            and self.config.escape_distance > 0.0
            and self.config.escape_max_steps > 0
        ):
            self._start_escape_phase()
            return
        self._start_lift_phase()
        return

    def _start_escape_or_align_phase(self) -> None:
        if (
            self.config.escape_enabled
            and not self._escape_completed
            and self.config.escape_distance > 0.0
            and self.config.escape_max_steps > 0
        ):
            self._start_escape_phase()
            return
        self._start_align_phase()

    def _start_escape_phase(self) -> None:
        self._recovery_phase = "escape"
        self._recovery_phase_steps_remaining = max(
            int(self.config.escape_max_steps),
            1,
        )
        self._escape_target_tcp_xyz = None
        if self.config.timeout_step > 0:
            self._next_timeout_step = (
                int(self._current_step) + 1 + int(self.config.timeout_step)
            )

    def _start_lift_phase(self) -> None:
        self._recovery_phase = "lift"
        self._recovery_phase_steps_remaining = max(
            int(self.config.lift_max_steps),
            1,
        )
        self._lift_target_tcp_z = None

    def _start_align_phase(self) -> None:
        self._recovery_phase = "align"
        self._recovery_phase_steps_remaining = max(
            int(self.config.align_steps),
            1,
        )

    def _sample_recovery_action(self) -> tuple[np.ndarray, dict[str, Any]]:
        if self._recovery_phase == "escape":
            action, info = self._sample_escape_action()
            self._recovery_phase_steps_remaining -= 1
            if info.get("auto_intervention_escape_done", False):
                self._escape_completed = True
                self._start_lift_phase()
                return self._sample_recovery_action()
            elif self._recovery_phase_steps_remaining <= 0:
                info["auto_intervention_escape_timed_out"] = True
                self._escape_completed = True
                self._start_lift_phase()
            return action, info

        if self._recovery_phase == "lift":
            action, info = self._sample_lift_action()
            if info.get("auto_intervention_lift_done", False):
                self._start_escape_or_align_phase()
                return self._sample_recovery_action()
            self._recovery_phase_steps_remaining -= 1
            if self._recovery_phase_steps_remaining <= 0:
                info["auto_intervention_lift_timed_out"] = True
                self._start_escape_or_align_phase()
                next_action, next_info = self._sample_recovery_action()
                next_info["auto_intervention_lift_timed_out"] = True
                return next_action, next_info
            return action, info

        if self._recovery_phase == "align":
            action, info = self._sample_align_action()
            self._recovery_phase_steps_remaining -= 1
            full_insert_ready = self._full_insert_ready(info)
            if info.get("auto_intervention_align_done", False):
                if self._takeover_mode == "full" and full_insert_ready:
                    self._start_insert_phase()
                    return self._sample_recovery_action()
                elif self._takeover_mode == "full":
                    info["auto_intervention_align_not_insert_ready"] = True
                    self._finish_takeover()
                else:
                    self._finish_takeover()
                    info["auto_intervention_skip_action"] = True
            elif self._recovery_phase_steps_remaining <= 0:
                info["auto_intervention_align_timed_out"] = True
                if self._takeover_mode == "full" and full_insert_ready:
                    self._start_insert_phase()
                    return self._sample_recovery_action()
                elif self._takeover_mode == "full":
                    info["auto_intervention_align_not_insert_ready"] = True
                    self._finish_takeover()
                else:
                    self._finish_takeover()
            return action, info

        if self._recovery_phase == "insert":
            action, info = self._sample_insert_action()
            self._insert_steps_remaining -= 1
            if (
                self._insert_steps_remaining <= 0
                or info.get("auto_intervention_finished_descent", False)
            ):
                self._start_hold_phase()
            return action, info

        if self._recovery_phase == "hold":
            action, info = self._sample_hold_action()
            self._hold_steps_remaining -= 1
            if self._hold_steps_remaining <= 0:
                self._finish_takeover()
            return action, info

        self._recovery_phase = ""
        return self._sample_expert_action()

    def _sample_escape_action(self) -> tuple[np.ndarray, dict[str, Any]]:
        target_tcp_xyz = None
        tcp_xyz = None
        error_base = None
        xy_error_norm = None
        try:
            target_tcp_xyz, tcp_xyz = self._target_tcp_xyz_away_from_port()
            error_base = target_tcp_xyz - tcp_xyz
            xy_error_norm = float(np.linalg.norm(error_base[:2]))
        except Exception as exc:
            action = self._base_up_action(0.0)
            return action, {
                "auto_intervention_expert": "rule_based_escape",
                "auto_intervention_phase": "escape",
                "auto_intervention_error": str(exc),
                "auto_intervention_action": action.astype(np.float32, copy=True),
            }

        escape_done = (
            xy_error_norm is not None
            and xy_error_norm <= float(self.config.escape_tolerance)
        )
        if escape_done:
            action = np.zeros(self.action_dim, dtype=np.float32)
        else:
            action = self._base_error_action(error_base)

        return action, {
            "auto_intervention_expert": "rule_based_escape",
            "auto_intervention_phase": "escape",
            "auto_intervention_motion_mode": "position_escape",
            "auto_intervention_use_position_escape": bool(not escape_done),
            "auto_intervention_target_tcp_xyz": (
                None if target_tcp_xyz is None else target_tcp_xyz.tolist()
            ),
            "auto_intervention_tcp_xyz": None if tcp_xyz is None else tcp_xyz.tolist(),
            "auto_intervention_escape_xy_error": xy_error_norm,
            "auto_intervention_escape_done": bool(escape_done),
            "auto_intervention_action": action.astype(np.float32, copy=True),
        }

    def _sample_lift_action(self) -> tuple[np.ndarray, dict[str, Any]]:
        target_tcp_z = None
        tcp_z = None
        z_error = None
        try:
            port_clearance_target_tcp_z, tcp_z = self._target_tcp_z_for_lift()
            if self._lift_target_tcp_z is None:
                self._lift_target_tcp_z = max(
                    port_clearance_target_tcp_z,
                    tcp_z + float(self.config.lift_min_raise),
                )
            target_tcp_z = self._lift_target_tcp_z
            z_error = target_tcp_z - tcp_z
        except Exception:
            pass

        lift_done = z_error is not None and z_error <= self.config.lift_tolerance
        if lift_done:
            action = np.zeros(self.action_dim, dtype=np.float32)
        else:
            action = self._base_up_action(self.config.lift_action)

        return action, {
            "auto_intervention_expert": "rule_based_lift",
            "auto_intervention_phase": "lift",
            "auto_intervention_motion_mode": "position_lift",
            "auto_intervention_use_position_lift": bool(not lift_done),
            "auto_intervention_target_tcp_z": target_tcp_z,
            "auto_intervention_tcp_z": tcp_z,
            "auto_intervention_lift_z_error": z_error,
            "auto_intervention_lift_done": bool(lift_done),
            "auto_intervention_action": action.astype(np.float32, copy=True),
        }

    def _sample_align_action(self) -> tuple[np.ndarray, dict[str, Any]]:
        try:
            target_tcp_xyz, tcp_xyz = self._target_tcp_xyz_above_port()
            if self._takeover_mode != "full" and self._lift_target_tcp_z is not None:
                target_tcp_xyz = target_tcp_xyz.copy()
                target_tcp_xyz[2] = max(
                    float(target_tcp_xyz[2]),
                    float(self._lift_target_tcp_z),
                    float(tcp_xyz[2]),
                )
            error_base = target_tcp_xyz - tcp_xyz
            position_error = float(np.linalg.norm(error_base))
            xy_error = float(np.linalg.norm(error_base[:2]))
            z_error = float(abs(error_base[2]))
        except Exception as exc:
            action = self._base_up_action(0.0)
            return action, {
                "auto_intervention_expert": "rule_based_align",
                "auto_intervention_phase": "align",
                "auto_intervention_error": str(exc),
                "auto_intervention_action": action.astype(np.float32, copy=True),
            }

        tolerance = (
            self.config.full_insert_align_tolerance
            if self._takeover_mode == "full"
            else self.config.align_tolerance
        )
        align_done = xy_error <= float(tolerance)
        if align_done:
            action = np.zeros(self.action_dim, dtype=np.float32)
        else:
            action = self._base_error_action(error_base)

        return np.clip(action, -1.0, 1.0), {
            "auto_intervention_expert": "ground_truth_align_above_port",
            "auto_intervention_phase": "align",
            "auto_intervention_motion_mode": "position_align",
            "auto_intervention_use_position_align": bool(not align_done),
            "auto_intervention_target_tcp_xyz": target_tcp_xyz.tolist(),
            "auto_intervention_tcp_xyz": tcp_xyz.tolist(),
            "auto_intervention_align_error": position_error,
            "auto_intervention_align_xy_error": xy_error,
            "auto_intervention_align_z_error": z_error,
            "auto_intervention_align_done": bool(align_done),
            "auto_intervention_align_preserve_lift_height": bool(
                self._takeover_mode != "full" and self._lift_target_tcp_z is not None
            ),
            "auto_intervention_action": action.astype(np.float32, copy=True),
        }

    def _start_insert_phase(self) -> None:
        self._recovery_phase = "insert"
        self._recovery_phase_steps_remaining = self._insert_steps_remaining

    def _full_insert_ready(self, info: dict[str, Any]) -> bool:
        if self._takeover_mode != "full":
            return True
        align_xy_error = info.get("auto_intervention_align_xy_error")
        if align_xy_error is None:
            return False
        return float(align_xy_error) <= float(self.config.full_insert_align_tolerance)

    def _sample_insert_action(self) -> tuple[np.ndarray, dict[str, Any]]:
        action, info = self._sample_expert_action()
        if action is None:
            self._finish_takeover()
            action = np.zeros(self.action_dim, dtype=np.float32)
        info.update(
            {
                "auto_intervention_phase": "insert",
                "auto_intervention_takeover_mode": self._takeover_mode,
                "auto_intervention_finished_descent": bool(
                    getattr(self.expert, "finished_descent", lambda: False)()
                ),
                "auto_intervention_insert_steps_remaining": int(
                    self._insert_steps_remaining
                ),
            }
        )
        return action, info

    def _start_hold_phase(self) -> None:
        if self._hold_steps_remaining > 0:
            self._recovery_phase = "hold"
            self._recovery_phase_steps_remaining = self._hold_steps_remaining
        else:
            self._finish_takeover()

    def _sample_hold_action(self) -> tuple[np.ndarray, dict[str, Any]]:
        action = np.zeros(self.action_dim, dtype=np.float32)
        return action, {
            "auto_intervention_expert": "rule_based_hold",
            "auto_intervention_phase": "hold",
            "auto_intervention_takeover_mode": self._takeover_mode,
            "auto_intervention_hold_steps_remaining": int(self._hold_steps_remaining),
            "auto_intervention_action": action.astype(np.float32, copy=True),
        }

    def _finish_takeover(self) -> None:
        self._recovery_phase = ""
        self._recovery_phase_steps_remaining = 0
        self._takeover_steps_remaining = 0
        self._retract_steps_remaining = 0
        self._insert_steps_remaining = 0
        self._hold_steps_remaining = 0
        self._escape_target_tcp_xyz = None
        self._lift_target_tcp_z = None
        self._escape_completed = False

    def _target_tcp_xyz_away_from_port(self) -> tuple[np.ndarray, np.ndarray]:
        port_tf = self.expert._lookup_transform(
            "base_link",
            self.expert.port_frame,
        ).transform
        plug_tf = self.expert._lookup_transform(
            "base_link",
            self.expert.cable_tip_frame,
        ).transform
        gripper_tf = self.expert._lookup_transform(
            "base_link",
            "gripper/tcp",
        ).transform

        tcp_xyz = np.array(
            [
                gripper_tf.translation.x,
                gripper_tf.translation.y,
                gripper_tf.translation.z,
            ],
            dtype=np.float64,
        )
        if self._escape_target_tcp_xyz is not None:
            return self._escape_target_tcp_xyz, tcp_xyz

        port_xy = np.array(
            [port_tf.translation.x, port_tf.translation.y],
            dtype=np.float64,
        )
        plug_xy = np.array(
            [plug_tf.translation.x, plug_tf.translation.y],
            dtype=np.float64,
        )
        tcp_xy = tcp_xyz[:2]
        away_xy = plug_xy - port_xy
        if np.linalg.norm(away_xy) < 1e-5:
            away_xy = tcp_xy - port_xy
        if np.linalg.norm(away_xy) < 1e-5:
            away_xy = np.array([1.0, 0.0], dtype=np.float64)
        away_xy = away_xy / max(float(np.linalg.norm(away_xy)), 1e-6)

        target_tcp_xyz = tcp_xyz.copy()
        target_tcp_xyz[:2] += away_xy * float(self.config.escape_distance)
        target_tcp_xyz[2] += float(self.config.escape_z_offset)
        self._escape_target_tcp_xyz = target_tcp_xyz
        return target_tcp_xyz, tcp_xyz

    def _target_tcp_z_above_port(self) -> tuple[float, float]:
        target_tcp_xyz, tcp_xyz = self._target_tcp_xyz_above_port()
        return float(target_tcp_xyz[2]), float(tcp_xyz[2])

    def _target_tcp_z_for_lift(self) -> tuple[float, float]:
        target_tcp_xyz, tcp_xyz = self._target_tcp_xyz_above_port(
            z_offset=float(self.config.lift_z_offset)
        )
        return float(target_tcp_xyz[2]), float(tcp_xyz[2])

    def _target_tcp_xyz_above_port(
        self,
        *,
        z_offset: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        port_tf = self.expert._lookup_transform(
            "base_link",
            self.expert.port_frame,
        ).transform
        plug_tf = self.expert._lookup_transform(
            "base_link",
            self.expert.cable_tip_frame,
        ).transform
        gripper_tf = self.expert._lookup_transform(
            "base_link",
            "gripper/tcp",
        ).transform

        tcp_xyz = np.array(
            [
                gripper_tf.translation.x,
                gripper_tf.translation.y,
                gripper_tf.translation.z,
            ],
            dtype=np.float64,
        )

        port_xyz = np.array(
            [
                port_tf.translation.x,
                port_tf.translation.y,
                port_tf.translation.z,
            ],
            dtype=np.float64,
        )
        plug_xyz = np.array(
            [
                plug_tf.translation.x,
                plug_tf.translation.y,
                plug_tf.translation.z,
            ],
            dtype=np.float64,
        )
        plug_tip_gripper_offset = tcp_xyz - plug_xyz
        if z_offset is None:
            if self._takeover_mode == "full":
                z_offset = self.config.full_z_offset
            else:
                z_offset = self.config.recover_z_offset
        target_tcp_xyz = np.array(
            [
                port_xyz[0],
                port_xyz[1],
                port_xyz[2] + float(z_offset) - plug_tip_gripper_offset[2],
            ],
            dtype=np.float64,
        )
        return target_tcp_xyz, tcp_xyz

    @staticmethod
    def _needs_retraction(reason: str) -> bool:
        return reason in {"force_threshold", "force_delta_threshold", "no_z_progress"}

    def _ensure_visible_expert_action(self, action: np.ndarray) -> np.ndarray:
        action = np.asarray(action, dtype=np.float32).reshape(-1).copy()
        min_norm = float(self.config.min_expert_action_norm)
        if min_norm <= 0.0 or action.size == 0:
            return action

        action_norm = float(np.linalg.norm(action))
        if action_norm >= min_norm:
            return action

        if action.size >= 3:
            z_sign = -1.0 if action[2] <= 0.0 else 1.0
            action[2] = z_sign * max(abs(float(action[2])), min_norm)
        else:
            action_norm = max(action_norm, 1e-6)
            action *= min_norm / action_norm
        return action


def _safe_float(values: np.ndarray, index: int) -> float | None:
    if values.shape[0] <= index:
        return None
    value = float(values[index])
    if not np.isfinite(value):
        return None
    return value
