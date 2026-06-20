from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from geometry_msgs.msg import Point, Pose, Quaternion
from rclpy.time import Time
from tf2_ros import TransformException

from aic_serl.adapters import CartesianVelocityActionAdapter


@dataclass(frozen=True)
class GroundTruthExpertConfig:
    """Parameters for a CheatCode-style ground-truth insertion expert."""

    approach_steps: int = 100
    max_steps: int = 600
    control_hz: float = 20.0
    initial_z_offset: float = 0.2
    min_z_offset: float = -0.015
    z_step: float = 0.0005
    success_distance: float = 0.02
    linear_gain: float = 1.0
    angular_gain: float = 1.0
    max_integrator_windup: float = 0.05
    integrator_gain: float = 0.15


class GroundTruthCableInsertionExpert:
    """Converts AIC ground-truth TF frames into normalized SERL actions."""

    def __init__(
        self,
        *,
        tf_buffer,
        task,
        action_adapter: CartesianVelocityActionAdapter,
        config: GroundTruthExpertConfig | None = None,
    ):
        self.tf_buffer = tf_buffer
        self.task = task
        self.action_adapter = action_adapter
        self.config = config or GroundTruthExpertConfig()
        self._tip_x_error_integrator = 0.0
        self._tip_y_error_integrator = 0.0
        self._z_offset = self.config.initial_z_offset

    @property
    def port_frame(self) -> str:
        return f"task_board/{self.task.target_module_name}/{self.task.port_name}_link"

    @property
    def cable_tip_frame(self) -> str:
        return f"{self.task.cable_name}/{self.task.plug_name}_link"

    @property
    def required_frames(self) -> tuple[str, ...]:
        return (self.port_frame, self.cable_tip_frame, "gripper/tcp")

    def sample_action(self, step: int) -> tuple[np.ndarray, dict[str, Any]]:
        if step < self.config.approach_steps:
            return self._sample_action_for_phase(
                slerp_fraction=step / max(float(self.config.approach_steps), 1.0),
                position_fraction=step / max(float(self.config.approach_steps), 1.0),
                z_offset=self.config.initial_z_offset,
                reset_xy_integrator=True,
                expert_name="ground_truth_cheat_code",
            )
        return self.sample_insertion_action()

    def _sample_action_for_phase(
        self,
        *,
        slerp_fraction: float,
        position_fraction: float,
        z_offset: float,
        reset_xy_integrator: bool,
        expert_name: str,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        port_tf = self._lookup_transform("base_link", self.port_frame).transform
        plug_tf = self._lookup_transform("base_link", self.cable_tip_frame).transform
        gripper_tf = self._lookup_transform("base_link", "gripper/tcp").transform

        target_xyz, target_quat = self._calc_gripper_target(
            port_tf=port_tf,
            plug_tf=plug_tf,
            gripper_tf=gripper_tf,
            slerp_fraction=slerp_fraction,
            position_fraction=position_fraction,
            z_offset=z_offset,
            reset_xy_integrator=reset_xy_integrator,
        )
        action = self._target_to_action(gripper_tf, target_xyz, target_quat)
        plug_xyz = _translation_to_array(plug_tf)
        port_xyz = _translation_to_array(port_tf)
        info = {
            "expert": expert_name,
            "z_offset": float(z_offset),
            "position_fraction": float(position_fraction),
            "plug_port_distance": float(np.linalg.norm(port_xyz - plug_xyz)),
            "target_position_error": float(
                np.linalg.norm(target_xyz - _translation_to_array(gripper_tf))
            ),
        }
        return action, info

    def sample_approach_action(self, step: int) -> tuple[np.ndarray, dict[str, Any]]:
        """Run only the CheatCode approach phase toward the aligned pose above port."""

        fraction = min(
            (step + 1) / max(float(self.config.approach_steps), 1.0),
            1.0,
        )
        return self._sample_action_for_phase(
            slerp_fraction=fraction,
            position_fraction=fraction,
            z_offset=self.config.initial_z_offset,
            reset_xy_integrator=True,
            expert_name="ground_truth_cheat_code_approach",
        )

    def sample_approach_pose(self, step: int) -> tuple[Pose, dict[str, Any]]:
        """Return the full base-frame target pose for the CheatCode approach phase."""

        fraction = min(
            (step + 1) / max(float(self.config.approach_steps), 1.0),
            1.0,
        )
        pose, info = self._sample_pose_for_phase(
            slerp_fraction=fraction,
            position_fraction=fraction,
            z_offset=self.config.initial_z_offset,
            reset_xy_integrator=True,
            expert_name="ground_truth_cheat_code_approach_pose",
        )
        return pose, info

    def sample_insertion_action(self) -> tuple[np.ndarray, dict[str, Any]]:
        """Run the post-approach insertion/descent phase only."""

        self._z_offset = max(
            self.config.min_z_offset,
            self._z_offset - self.config.z_step,
        )
        return self._sample_action_for_phase(
            slerp_fraction=1.0,
            position_fraction=1.0,
            z_offset=self._z_offset,
            reset_xy_integrator=False,
            expert_name="ground_truth_cheat_code_insertion",
        )

    def _sample_pose_for_phase(
        self,
        *,
        slerp_fraction: float,
        position_fraction: float,
        z_offset: float,
        reset_xy_integrator: bool,
        expert_name: str,
    ) -> tuple[Pose, dict[str, Any]]:
        port_tf = self._lookup_transform("base_link", self.port_frame).transform
        plug_tf = self._lookup_transform("base_link", self.cable_tip_frame).transform
        gripper_tf = self._lookup_transform("base_link", "gripper/tcp").transform

        target_xyz, target_quat = self._calc_gripper_target(
            port_tf=port_tf,
            plug_tf=plug_tf,
            gripper_tf=gripper_tf,
            slerp_fraction=slerp_fraction,
            position_fraction=position_fraction,
            z_offset=z_offset,
            reset_xy_integrator=reset_xy_integrator,
        )
        plug_xyz = _translation_to_array(plug_tf)
        port_xyz = _translation_to_array(port_tf)
        pose = Pose(
            position=Point(
                x=float(target_xyz[0]),
                y=float(target_xyz[1]),
                z=float(target_xyz[2]),
            ),
            orientation=_wxyz_to_geometry_quat(target_quat),
        )
        info = {
            "expert": expert_name,
            "z_offset": float(z_offset),
            "position_fraction": float(position_fraction),
            "plug_port_distance": float(np.linalg.norm(port_xyz - plug_xyz)),
            "target_position_error": float(
                np.linalg.norm(target_xyz - _translation_to_array(gripper_tf))
            ),
        }
        return pose, info

    def succeeded(self) -> bool:
        port_tf = self._lookup_transform("base_link", self.port_frame).transform
        plug_tf = self._lookup_transform("base_link", self.cable_tip_frame).transform
        return (
            np.linalg.norm(_translation_to_array(port_tf) - _translation_to_array(plug_tf))
            <= self.config.success_distance
        )

    def finished_descent(self) -> bool:
        return self._z_offset <= self.config.min_z_offset

    def _lookup_transform(self, target_frame: str, source_frame: str):
        return self.tf_buffer.lookup_transform(target_frame, source_frame, Time())

    def _calc_gripper_target(
        self,
        *,
        port_tf,
        plug_tf,
        gripper_tf,
        slerp_fraction: float,
        position_fraction: float,
        z_offset: float,
        reset_xy_integrator: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        q_port = _geometry_quat_to_wxyz(port_tf.rotation)
        q_plug = _geometry_quat_to_wxyz(plug_tf.rotation)
        q_gripper = _geometry_quat_to_wxyz(gripper_tf.rotation)

        q_diff = _quat_multiply(q_port, _quat_inverse(q_plug))
        q_gripper_target = _quat_multiply(q_diff, q_gripper)
        q_gripper_target = _quat_slerp(q_gripper, q_gripper_target, slerp_fraction)

        gripper_xyz = _translation_to_array(gripper_tf)
        port_xyz = _translation_to_array(port_tf)
        plug_xyz = _translation_to_array(plug_tf)
        plug_tip_gripper_offset = gripper_xyz - plug_xyz

        tip_x_error = port_xyz[0] - plug_xyz[0]
        tip_y_error = port_xyz[1] - plug_xyz[1]
        if reset_xy_integrator:
            self._tip_x_error_integrator = 0.0
            self._tip_y_error_integrator = 0.0
        else:
            windup = self.config.max_integrator_windup
            self._tip_x_error_integrator = float(
                np.clip(self._tip_x_error_integrator + tip_x_error, -windup, windup)
            )
            self._tip_y_error_integrator = float(
                np.clip(self._tip_y_error_integrator + tip_y_error, -windup, windup)
            )

        target_x = port_xyz[0] + self.config.integrator_gain * self._tip_x_error_integrator
        target_y = port_xyz[1] + self.config.integrator_gain * self._tip_y_error_integrator
        target_z = port_xyz[2] + z_offset - plug_tip_gripper_offset[2]
        target_xyz = np.array([target_x, target_y, target_z], dtype=np.float64)
        blended_xyz = (
            position_fraction * target_xyz + (1.0 - position_fraction) * gripper_xyz
        )
        return blended_xyz, q_gripper_target

    def _target_to_action(
        self,
        gripper_tf,
        target_xyz: np.ndarray,
        target_quat_wxyz: np.ndarray,
    ) -> np.ndarray:
        gripper_xyz = _translation_to_array(gripper_tf)
        q_gripper = _geometry_quat_to_wxyz(gripper_tf.rotation)
        rotation_base_from_tcp = _quat_to_matrix(q_gripper)

        linear_error_base = target_xyz - gripper_xyz
        linear_action_base = (
            self.config.linear_gain
            * linear_error_base
            / max(float(self.action_adapter.linear_scale), 1e-6)
        )

        q_error_base = _quat_multiply(target_quat_wxyz, _quat_inverse(q_gripper))
        angular_error_base = _quat_to_rotvec(q_error_base)
        angular_action_base = (
            self.config.angular_gain
            * angular_error_base
            / max(float(self.action_adapter.angular_scale), 1e-6)
        )

        if self.action_adapter.frame_id == "gripper/tcp":
            linear_action = rotation_base_from_tcp.T @ linear_action_base
            angular_action = rotation_base_from_tcp.T @ angular_action_base
        else:
            linear_action = linear_action_base
            angular_action = angular_action_base

        return np.clip(
            np.concatenate([linear_action, angular_action]).astype(np.float32),
            -1.0,
            1.0,
        )


def _translation_to_array(transform) -> np.ndarray:
    return np.array(
        [
            transform.translation.x,
            transform.translation.y,
            transform.translation.z,
        ],
        dtype=np.float64,
    )


def _geometry_quat_to_wxyz(quaternion) -> np.ndarray:
    return _quat_normalize(
        np.array(
            [quaternion.w, quaternion.x, quaternion.y, quaternion.z],
            dtype=np.float64,
        )
    )


def _wxyz_to_geometry_quat(q: np.ndarray) -> Quaternion:
    q = _quat_normalize(q)
    return Quaternion(
        w=float(q[0]),
        x=float(q[1]),
        y=float(q[2]),
        z=float(q[3]),
    )


def _quat_normalize(q: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(q)
    if norm <= 0.0:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / norm


def _quat_inverse(q: np.ndarray) -> np.ndarray:
    q = _quat_normalize(q)
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def _quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return _quat_normalize(
        np.array(
            [
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ],
            dtype=np.float64,
        )
    )


def _quat_slerp(q0: np.ndarray, q1: np.ndarray, fraction: float) -> np.ndarray:
    fraction = float(np.clip(fraction, 0.0, 1.0))
    q0 = _quat_normalize(q0)
    q1 = _quat_normalize(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        return _quat_normalize(q0 + fraction * (q1 - q0))
    theta_0 = math.acos(np.clip(dot, -1.0, 1.0))
    sin_theta_0 = math.sin(theta_0)
    theta = theta_0 * fraction
    s0 = math.sin(theta_0 - theta) / sin_theta_0
    s1 = math.sin(theta) / sin_theta_0
    return _quat_normalize(s0 * q0 + s1 * q1)


def _quat_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = _quat_normalize(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    q = _quat_normalize(q)
    if q[0] < 0.0:
        q = -q
    vector = q[1:]
    vector_norm = np.linalg.norm(vector)
    if vector_norm < 1e-8:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * math.atan2(vector_norm, q[0])
    return vector / vector_norm * angle
