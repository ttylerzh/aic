from dataclasses import dataclass
from typing import Protocol

import numpy as np
from aic_control_interfaces.msg import MotionUpdate, TrajectoryGenerationMode
from geometry_msgs.msg import Twist, Vector3, Wrench
from rclpy.clock import Clock


class ActionAdapter(Protocol):
    """Converts a SERL action vector into an AIC controller command."""

    def to_motion_update(self, action: np.ndarray, clock: Clock) -> MotionUpdate:
        ...


@dataclass(frozen=True)
class CartesianVelocityActionAdapter:
    """Maps normalized xyz or 6D actions to Cartesian velocity commands."""

    linear_scale: float = 0.025
    angular_scale: float = 0.25
    frame_id: str = "gripper/tcp"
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
        motion_update = MotionUpdate()
        motion_update.header.frame_id = self.frame_id
        motion_update.header.stamp = clock.now().to_msg()
        motion_update.velocity = Twist(
            linear=Vector3(
                x=float(action[0] * self.linear_scale),
                y=float(action[1] * self.linear_scale),
                z=float(action[2] * self.linear_scale),
            ),
            angular=Vector3(
                x=float(action[3] * self.angular_scale),
                y=float(action[4] * self.angular_scale),
                z=float(action[5] * self.angular_scale),
            ),
        )
        motion_update.target_stiffness = np.diag(self.stiffness).flatten()
        motion_update.target_damping = np.diag(self.damping).flatten()
        motion_update.feedforward_wrench_at_tip = Wrench(
            force=Vector3(x=0.0, y=0.0, z=0.0),
            torque=Vector3(x=0.0, y=0.0, z=0.0),
        )
        motion_update.wrench_feedback_gains_at_tip = [0.0] * 6
        motion_update.trajectory_generation_mode.mode = (
            TrajectoryGenerationMode.MODE_VELOCITY
        )
        return motion_update
