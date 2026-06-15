from __future__ import annotations

import argparse
import os
from pathlib import Path
import pickle as pkl
from typing import Any

_matplotlib_config_dir = Path("/tmp/matplotlib")
_matplotlib_config_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_matplotlib_config_dir))

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from aic_serl.adapters.image_crop import ImageCrop, parse_image_crop, resize_nearest
from aic_serl.configs import make_cable_insertion_observation_spec
from aic_serl.demos.demo_viewer import extract_image, find_image_keys, resolve_demo_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Preview AIC-SERL image crop settings. Use raw camera image files for "
            "ROI tuning; demo pickles only contain already-processed observations."
        ),
    )
    parser.add_argument("path", type=Path, help="Image file, demo .pkl, or demo directory.")
    parser.add_argument(
        "--crop",
        required=True,
        help="Crop in 'y0:y1,x0:x1' format, e.g. '250:850,300:900'.",
    )
    parser.add_argument(
        "--camera",
        choices=("left", "center", "right"),
        default="center",
        help="Camera key to read when path is a demo pickle.",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=0,
        help="Transition index to read when path is a demo pickle.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path to save the preview figure instead of opening a window.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    crop = parse_image_crop(args.crop)
    if crop is None:
        raise ValueError("--crop must not be empty")

    image, title = load_preview_image(args.path, args.camera, args.step)
    preview_crop(image=image, crop=crop, title=title, output=args.output)


def load_preview_image(path: Path, camera: str, step: int) -> tuple[np.ndarray, str]:
    path = path.expanduser()
    if path.is_dir() or path.suffix.lower() == ".pkl":
        demo_path = resolve_demo_path(path)
        with demo_path.open("rb") as f:
            transitions = pkl.load(f)
        if not isinstance(transitions, list) or not transitions:
            raise ValueError(f"No transitions found in {demo_path}")
        image_keys = find_image_keys(transitions)
        if camera not in image_keys:
            raise ValueError(
                f"Camera {camera!r} not found in {demo_path}. Available: {image_keys}"
            )
        index = int(np.clip(step, 0, len(transitions) - 1))
        return (
            _ensure_rgb_uint8(extract_image(transitions[index], camera)),
            f"{demo_path} | {camera} | step {index}",
        )

    image = plt.imread(path)
    return _ensure_rgb_uint8(image), str(path)


def preview_crop(
    *,
    image: np.ndarray,
    crop: ImageCrop,
    title: str,
    output: Path | None,
) -> None:
    cropped = crop.apply(image)
    resized = resize_nearest(
        cropped,
        make_cable_insertion_observation_spec().image_shape,
    )

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle(title)

    axes[0].imshow(image)
    axes[0].set_title(f"source {image.shape[1]}x{image.shape[0]}")
    axes[0].add_patch(
        patches.Rectangle(
            (crop.x0, crop.y0),
            crop.x1 - crop.x0,
            crop.y1 - crop.y0,
            linewidth=1.8,
            edgecolor="tab:red",
            facecolor="none",
        )
    )

    axes[1].imshow(cropped)
    axes[1].set_title(f"crop {crop.as_env_value()}")

    axes[2].imshow(resized)
    axes[2].set_title("SERL input 128x128")

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout()
    if output is not None:
        output = output.expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=160)
        print(f"Saved crop preview to {output}")
    else:
        plt.show()


def _ensure_rgb_uint8(image: Any) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    if array.ndim != 3:
        raise ValueError(f"Expected image array with 2 or 3 dims, got {array.shape}")
    if array.shape[-1] == 4:
        array = array[..., :3]
    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=2)
    if np.issubdtype(array.dtype, np.floating):
        finite = array[np.isfinite(array)]
        if finite.size and finite.max() <= 1.0:
            array = array * 255.0
        array = np.clip(array, 0.0, 255.0)
    return array.astype(np.uint8, copy=False)


if __name__ == "__main__":
    main()
