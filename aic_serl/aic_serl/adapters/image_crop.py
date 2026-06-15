from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ImageCrop:
    """Pixel ROI before resizing: y0:y1, x0:x1."""

    y0: int
    y1: int
    x0: int
    x1: int

    def apply(self, image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        y0 = _clamp(self.y0, 0, height)
        y1 = _clamp(self.y1, 0, height)
        x0 = _clamp(self.x0, 0, width)
        x1 = _clamp(self.x1, 0, width)
        if y1 <= y0 or x1 <= x0:
            raise ValueError(
                "Invalid image crop after clamping to image bounds: "
                f"{self.as_env_value()} for image shape {image.shape}"
            )
        return image[y0:y1, x0:x1]

    def as_env_value(self) -> str:
        return f"{self.y0}:{self.y1},{self.x0}:{self.x1}"


def parse_image_crop(value: str | None) -> ImageCrop | None:
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None

    parts = value.split(",")
    if len(parts) != 2:
        raise ValueError(
            f"Invalid image crop {value!r}. Expected format 'y0:y1,x0:x1'."
        )
    y0, y1 = _parse_range(parts[0], value)
    x0, x1 = _parse_range(parts[1], value)
    if y1 <= y0 or x1 <= x0:
        raise ValueError(
            f"Invalid image crop {value!r}. Expected y1 > y0 and x1 > x0."
        )
    return ImageCrop(y0=y0, y1=y1, x0=x0, x1=x1)


def resize_nearest(image: np.ndarray, target_shape: tuple[int, int, int]) -> np.ndarray:
    target_h, target_w, target_c = target_shape
    if image.shape[2] != target_c:
        raise ValueError(
            f"Expected {target_c} image channels after conversion, got {image.shape[2]}"
        )
    y_idx = np.linspace(0, image.shape[0] - 1, target_h).astype(np.intp)
    x_idx = np.linspace(0, image.shape[1] - 1, target_w).astype(np.intp)
    return image[y_idx][:, x_idx]


def _parse_range(part: str, original_value: str) -> tuple[int, int]:
    bounds = part.split(":")
    if len(bounds) != 2:
        raise ValueError(
            f"Invalid image crop {original_value!r}. Expected format 'y0:y1,x0:x1'."
        )
    try:
        return int(bounds[0]), int(bounds[1])
    except ValueError as exc:
        raise ValueError(
            f"Invalid image crop {original_value!r}. Bounds must be integers."
        ) from exc


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(value, high))
