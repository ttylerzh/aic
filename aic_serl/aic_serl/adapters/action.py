from dataclasses import dataclass
from typing import Protocol

import numpy as np
from aic_control_interfaces.msg import MotionUpdate, TrajectoryGenerationMode
from geometry_msgs.msg import Point, Pose, Vector3, Wrench
from rclpy.clock import Clock
from rclpy.time import Time


class ActionAdapter(Protocol):
    """Converts a SERL action vector into an AIC controller command."""

    def to_motion_update(self, action: np.ndarray, clock: Clock) -> MotionUpdate:
        ...

    def to_pose_motion_update(self, pose: Pose, clock: Clock) -> MotionUpdate:
        ...


@dataclass(frozen=True)
class CartesianVelocityActionAdapter:
    """Maps normalized xyz actions to end-effector pose increments.

    The class name is kept for compatibility with existing imports. Its control
    semantics match the original HIL-SERL Franka environment more closely:
    normalized xyz is interpreted as a small delta in ``frame_id`` and converted
    into a base-frame position target. Orientation is held fixed.
    """

    linear_scale: float = 0.003
    angular_scale: float = 0.25
    frame_id: str = "gripper/tcp"
    target_frame: str = "base_link"
    tcp_frame: str = "gripper/tcp"
    tf_buffer: object | None = None
    stiffness: tuple[float, float, float, float, float, float] = (
        150.0,
        150.0,
        150.0,
        150.0,
        150.0,
        150.0,
    )
    damping: tuple[float, float, float, float, float, float] = (
        100.0,
        100.0,
        100.0,
        100.0,
        100.0,
        100.0,
    )

    def to_motion_update(self, action: np.ndarray, clock: Clock) -> MotionUpdate:
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        if action.shape[0] == 3:
            action = np.concatenate([action, np.zeros(3, dtype=np.float64)])
        elif action.shape[0] != 6:
            raise ValueError(f"Expected 3D xyz or 6D action, got shape {action.shape}")

        action = np.clip(action, -1.0, 1.0)
        if self.tf_buffer is None:
            raise RuntimeError(
                "CartesianVelocityActionAdapter now requires a tf_buffer to "
                "convert xyz pose increments into position targets."
            )

        tcp_tf = self.tf_buffer.lookup_transform(
            self.target_frame,
            self.tcp_frame,
            Time(),
        ).transform
        current_xyz = np.array(
            [
                tcp_tf.translation.x,
                tcp_tf.translation.y,
                tcp_tf.translation.z,
            ],
            dtype=np.float64,
        )
        delta_xyz = action[:3] * float(self.linear_scale)
        if self.frame_id == self.tcp_frame:
            delta_xyz = _quat_to_matrix(
                np.array(
                    [
                        tcp_tf.rotation.w,
                        tcp_tf.rotation.x,
                        tcp_tf.rotation.y,
                        tcp_tf.rotation.z,
                    ],
                    dtype=np.float64,
                )
            ) @ delta_xyz
        target_xyz = current_xyz + delta_xyz

        pose = Pose(
            position=Point(
                x=float(target_xyz[0]),
                y=float(target_xyz[1]),
                z=float(target_xyz[2]),
            ),
            orientation=tcp_tf.rotation,
        )
        return self.to_pose_motion_update(pose, clock)

    def to_pose_motion_update(self, pose: Pose, clock: Clock) -> MotionUpdate:
        """Build a base-frame position command for a fully specified TCP pose."""

        motion_update = MotionUpdate()
        motion_update.header.frame_id = self.target_frame
        motion_update.header.stamp = clock.now().to_msg()
        motion_update.pose = pose
        motion_update.target_stiffness = np.diag(self.stiffness).flatten()
        motion_update.target_damping = np.diag(self.damping).flatten()
        motion_update.feedforward_wrench_at_tip = Wrench(
            force=Vector3(x=0.0, y=0.0, z=0.0),
            torque=Vector3(x=0.0, y=0.0, z=0.0),
        )
        motion_update.wrench_feedback_gains_at_tip = [0.0] * 6
        motion_update.trajectory_generation_mode.mode = (
            TrajectoryGenerationMode.MODE_POSITION
        )
        return motion_update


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
