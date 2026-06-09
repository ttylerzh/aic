from dataclasses import dataclass

import numpy as np
from aic_model_interfaces.msg import Observation


@dataclass(frozen=True)
class SerlObservationSpec:
    """Defines the first SERL observation contract for AIC cable insertion."""

    image_keys: tuple[str, ...] = ("left", "center", "right")
    state_keys: tuple[str, ...] = (
        "tcp_pose",
        "tcp_vel",
        "tcp_force",
        "tcp_torque",
        "joint_pos",
        "tcp_error",
    )


class ObservationAdapter:
    """Converts AIC Observation messages into SERL-style dict observations."""

    def __init__(self, spec: SerlObservationSpec | None = None):
        self.spec = spec or SerlObservationSpec()

    def to_serl(self, observation: Observation) -> dict:
        return {
            "images": {
                "left": self._image_to_numpy(observation.left_image),
                "center": self._image_to_numpy(observation.center_image),
                "right": self._image_to_numpy(observation.right_image),
            },
            "state": {
                "tcp_pose": self._pose_to_numpy(
                    observation.controller_state.tcp_pose
                ),
                "tcp_vel": self._twist_to_numpy(
                    observation.controller_state.tcp_velocity
                ),
                "tcp_force": np.array(
                    [
                        observation.wrist_wrench.wrench.force.x,
                        observation.wrist_wrench.wrench.force.y,
                        observation.wrist_wrench.wrench.force.z,
                    ],
                    dtype=np.float32,
                ),
                "tcp_torque": np.array(
                    [
                        observation.wrist_wrench.wrench.torque.x,
                        observation.wrist_wrench.wrench.torque.y,
                        observation.wrist_wrench.wrench.torque.z,
                    ],
                    dtype=np.float32,
                ),
                "joint_pos": np.asarray(
                    observation.joint_states.position[:6], dtype=np.float32
                ),
                "tcp_error": np.asarray(
                    observation.controller_state.tcp_error, dtype=np.float32
                ),
            },
        }

    @staticmethod
    def _image_to_numpy(image_msg) -> np.ndarray:
        channels = 3
        if image_msg.height == 0 or image_msg.width == 0:
            return np.zeros((0, 0, channels), dtype=np.uint8)
        return np.frombuffer(image_msg.data, dtype=np.uint8).reshape(
            image_msg.height, image_msg.width, channels
        )

    @staticmethod
    def _pose_to_numpy(pose) -> np.ndarray:
        return np.array(
            [
                pose.position.x,
                pose.position.y,
                pose.position.z,
                pose.orientation.x,
                pose.orientation.y,
                pose.orientation.z,
                pose.orientation.w,
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _twist_to_numpy(twist) -> np.ndarray:
        return np.array(
            [
                twist.linear.x,
                twist.linear.y,
                twist.linear.z,
                twist.angular.x,
                twist.angular.y,
                twist.angular.z,
            ],
            dtype=np.float32,
        )
