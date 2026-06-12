from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from aic_model_interfaces.msg import Observation


@dataclass(frozen=True)
class SerlObservationSpec:
    """Defines the first SERL observation contract for AIC cable insertion."""

    image_keys: tuple[str, ...] = ("left", "center", "right")
    image_shape: tuple[int, int, int] = (128, 128, 3)
    state_keys: tuple[str, ...] = (
        "tcp_pose",
        "tcp_vel",
        "tcp_force",
        "tcp_torque",
    )
    state_dims: ClassVar[dict[str, int]] = {
        "tcp_pose": 6,
        "tcp_vel": 6,
        "tcp_force": 3,
        "tcp_torque": 3,
    }

    @property
    def state_dim(self) -> int:
        return sum(self.state_dims[key] for key in self.state_keys)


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
                "tcp_pose": self._pose_to_xyz_euler(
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
            },
        }

    def to_serl_flat(self, observation: Observation) -> dict:
        """Return the flattened observation structure expected by SERL agents."""

        obs = self.to_serl(observation)
        return {
            "state": self.flatten_state(obs),
            **obs["images"],
        }

    def flatten_state(self, obs: dict) -> np.ndarray:
        return np.concatenate(
            [np.asarray(obs["state"][key], dtype=np.float32).reshape(-1)
             for key in self.spec.state_keys],
            dtype=np.float32,
        )

    def _image_to_numpy(self, image_msg) -> np.ndarray:
        target_shape = self.spec.image_shape
        if image_msg.height == 0 or image_msg.width == 0:
            return np.zeros(target_shape, dtype=np.uint8)

        encoding = getattr(image_msg, "encoding", "").lower()
        channels = self._channels_for_encoding(encoding, image_msg)
        raw = self._image_data_to_numpy(image_msg)
        step = int(getattr(image_msg, "step", 0) or image_msg.width * channels)
        expected_size = int(image_msg.height * step)
        if raw.size < expected_size:
            raise ValueError(
                "Image data is shorter than expected for "
                f"{image_msg.height}x{image_msg.width} {encoding or 'unknown'}"
            )

        image = raw[:expected_size].reshape(image_msg.height, step)
        image = image[:, : image_msg.width * channels].reshape(
            image_msg.height, image_msg.width, channels
        )
        if channels == 1:
            image = np.repeat(image, 3, axis=2)
        elif channels == 4:
            image = image[:, :, :3]

        if image.shape != target_shape:
            image = self._resize_nearest(image, target_shape)
        return image.astype(np.uint8, copy=False)

    @staticmethod
    def _pose_to_xyz_euler(pose) -> np.ndarray:
        euler = ObservationAdapter._quat_to_euler_xyz(
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        )
        return np.array(
            [
                pose.position.x,
                pose.position.y,
                pose.position.z,
                euler[0],
                euler[1],
                euler[2],
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _quat_to_euler_xyz(x: float, y: float, z: float, w: float) -> tuple[float, float, float]:
        norm = np.sqrt(x * x + y * y + z * z + w * w)
        if norm <= 0.0:
            return 0.0, 0.0, 0.0
        x, y, z, w = x / norm, y / norm, z / norm, w / norm

        sinr_cosp = 2.0 * (w * x + y * z)
        cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
        roll = np.arctan2(sinr_cosp, cosr_cosp)

        sinp = 2.0 * (w * y - z * x)
        pitch = np.arcsin(np.clip(sinp, -1.0, 1.0))

        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        yaw = np.arctan2(siny_cosp, cosy_cosp)
        return float(roll), float(pitch), float(yaw)

    @staticmethod
    def _channels_for_encoding(encoding: str, image_msg) -> int:
        if encoding in {"mono8", "8uc1"}:
            return 1
        if encoding in {"rgba8", "bgra8", "8uc4"}:
            return 4
        if encoding in {"rgb8", "bgr8", "8uc3", ""}:
            return 3

        data_len = len(getattr(image_msg, "data", []))
        pixels = max(int(image_msg.height) * int(image_msg.width), 1)
        inferred = data_len // pixels
        if inferred in {1, 3, 4}:
            return inferred
        raise ValueError(f"Unsupported image encoding: {encoding}")

    @staticmethod
    def _image_data_to_numpy(image_msg) -> np.ndarray:
        try:
            return np.frombuffer(image_msg.data, dtype=np.uint8)
        except TypeError:
            return np.asarray(image_msg.data, dtype=np.uint8)

    @staticmethod
    def _resize_nearest(image: np.ndarray, target_shape: tuple[int, int, int]) -> np.ndarray:
        target_h, target_w, target_c = target_shape
        if image.shape[2] != target_c:
            raise ValueError(
                f"Expected {target_c} image channels after conversion, got {image.shape[2]}"
            )
        y_idx = np.linspace(0, image.shape[0] - 1, target_h).astype(np.intp)
        x_idx = np.linspace(0, image.shape[1] - 1, target_w).astype(np.intp)
        return image[y_idx][:, x_idx]

    @staticmethod
    def _sequence_to_numpy(values, *, size: int) -> np.ndarray:
        result = np.zeros(size, dtype=np.float32)
        values_array = np.asarray(values, dtype=np.float32).reshape(-1)
        n_values = min(size, values_array.shape[0])
        result[:n_values] = values_array[:n_values]
        return result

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
