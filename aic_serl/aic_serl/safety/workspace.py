from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from aic_control_interfaces.msg import MotionUpdate, TrajectoryGenerationMode
from rclpy.time import Time


@dataclass
class WorkspaceSafetyLimiter:
    """Clip Cartesian motion updates to a target-centered xyz safety box."""

    tf_buffer: Any
    center_frame: str
    low_offset: tuple[float, float, float]
    high_offset: tuple[float, float, float]
    tcp_frame: str = "gripper/tcp"
    base_frame: str = "base_link"
    control_dt: float = 0.25
    enabled: bool = True

    def __post_init__(self) -> None:
        self.low_offset = _as_xyz(self.low_offset)
        self.high_offset = _as_xyz(self.high_offset)
        self.control_dt = max(float(self.control_dt), 0.0)

    def filter_motion_update(
        self,
        motion_update: MotionUpdate,
        *,
        info: dict | None = None,
    ) -> MotionUpdate:
        if not self.enabled:
            return motion_update

        try:
            low, high = self._workspace_bounds()
            tcp_xyz = self._tcp_xyz()
        except Exception as exc:
            if info is not None:
                info["workspace_safety_error"] = str(exc)
                info["workspace_safety_applied"] = False
            return motion_update

        mode = int(motion_update.trajectory_generation_mode.mode)
        if mode == TrajectoryGenerationMode.MODE_POSITION:
            target_xyz = np.array(
                [
                    motion_update.pose.position.x,
                    motion_update.pose.position.y,
                    motion_update.pose.position.z,
                ],
                dtype=np.float64,
            )
            clipped_xyz = np.clip(target_xyz, low, high)
            motion_update.pose.position.x = float(clipped_xyz[0])
            motion_update.pose.position.y = float(clipped_xyz[1])
            motion_update.pose.position.z = float(clipped_xyz[2])
            self._update_info(
                info=info,
                mode="position",
                low=low,
                high=high,
                current_xyz=tcp_xyz,
                target_xyz=target_xyz,
                clipped_xyz=clipped_xyz,
            )
            return motion_update

        if mode == TrajectoryGenerationMode.MODE_VELOCITY:
            velocity_base = self._velocity_base(motion_update)
            requested_next_xyz = tcp_xyz + velocity_base * self.control_dt
            clipped_next_xyz = np.clip(requested_next_xyz, low, high)
            clipped_velocity_base = (
                (clipped_next_xyz - tcp_xyz) / self.control_dt
                if self.control_dt > 0.0
                else np.zeros(3, dtype=np.float64)
            )
            clipped_velocity_frame = self._velocity_from_base(
                clipped_velocity_base,
                motion_update.header.frame_id,
            )
            motion_update.velocity.linear.x = float(clipped_velocity_frame[0])
            motion_update.velocity.linear.y = float(clipped_velocity_frame[1])
            motion_update.velocity.linear.z = float(clipped_velocity_frame[2])
            self._update_info(
                info=info,
                mode="velocity",
                low=low,
                high=high,
                current_xyz=tcp_xyz,
                target_xyz=requested_next_xyz,
                clipped_xyz=clipped_next_xyz,
            )
            return motion_update

        if info is not None:
            info["workspace_safety_applied"] = False
            info["workspace_safety_unsupported_mode"] = mode
        return motion_update

    def _workspace_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        center_tf = self.tf_buffer.lookup_transform(
            self.base_frame,
            self.center_frame,
            Time(),
        ).transform
        center_xyz = np.array(
            [
                center_tf.translation.x,
                center_tf.translation.y,
                center_tf.translation.z,
            ],
            dtype=np.float64,
        )
        return center_xyz + self.low_offset, center_xyz + self.high_offset

    def _tcp_xyz(self) -> np.ndarray:
        tcp_tf = self.tf_buffer.lookup_transform(
            self.base_frame,
            self.tcp_frame,
            Time(),
        ).transform
        return np.array(
            [
                tcp_tf.translation.x,
                tcp_tf.translation.y,
                tcp_tf.translation.z,
            ],
            dtype=np.float64,
        )

    def _velocity_base(self, motion_update: MotionUpdate) -> np.ndarray:
        velocity = np.array(
            [
                motion_update.velocity.linear.x,
                motion_update.velocity.linear.y,
                motion_update.velocity.linear.z,
            ],
            dtype=np.float64,
        )
        if motion_update.header.frame_id == self.tcp_frame:
            return self._rotation_base_from_frame(self.tcp_frame) @ velocity
        return velocity

    def _velocity_from_base(
        self,
        velocity_base: np.ndarray,
        frame_id: str,
    ) -> np.ndarray:
        if frame_id == self.tcp_frame:
            return self._rotation_base_from_frame(self.tcp_frame).T @ velocity_base
        return velocity_base

    def _rotation_base_from_frame(self, frame_id: str) -> np.ndarray:
        tf = self.tf_buffer.lookup_transform(self.base_frame, frame_id, Time()).transform
        return _quat_to_matrix(
            np.array(
                [tf.rotation.w, tf.rotation.x, tf.rotation.y, tf.rotation.z],
                dtype=np.float64,
            )
        )

    @staticmethod
    def _update_info(
        *,
        info: dict | None,
        mode: str,
        low: np.ndarray,
        high: np.ndarray,
        current_xyz: np.ndarray,
        target_xyz: np.ndarray,
        clipped_xyz: np.ndarray,
    ) -> None:
        if info is None:
            return
        clipped = bool(np.any(np.abs(clipped_xyz - target_xyz) > 1e-9))
        info.update(
            {
                "workspace_safety_applied": True,
                "workspace_safety_mode": mode,
                "workspace_safety_clipped": clipped,
                "workspace_safety_low": low.astype(float).tolist(),
                "workspace_safety_high": high.astype(float).tolist(),
                "workspace_safety_current_xyz": current_xyz.astype(float).tolist(),
                "workspace_safety_target_xyz": target_xyz.astype(float).tolist(),
                "workspace_safety_clipped_xyz": clipped_xyz.astype(float).tolist(),
            }
        )


def _as_xyz(value) -> tuple[float, float, float]:
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.shape != (3,):
        raise ValueError(f"Expected xyz tuple with shape (3,), got {array.shape}")
    return (float(array[0]), float(array[1]), float(array[2]))


def _quat_to_matrix(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(4)
    norm = np.linalg.norm(q)
    if norm <= 0.0:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
