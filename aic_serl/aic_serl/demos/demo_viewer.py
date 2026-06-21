from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import pickle as pkl
from typing import Any

_matplotlib_config_dir = Path("/tmp/matplotlib")
_matplotlib_config_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_matplotlib_config_dir))

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.widgets import Button, Slider
import numpy as np


IMAGE_KEYS = ("left", "center", "right", "wrist", "front")
ACTION_LINEAR_SCALE_M = 0.003
STATE_LABELS = (
    "tcp_x",
    "tcp_y",
    "tcp_z",
    "tcp_roll",
    "tcp_pitch",
    "tcp_yaw",
    "tcp_vx",
    "tcp_vy",
    "tcp_vz",
    "tcp_wx",
    "tcp_wy",
    "tcp_wz",
    "force_x",
    "force_y",
    "force_z",
    "torque_x",
    "torque_y",
    "torque_z",
)
ACTION_LABELS = ("action_x", "action_y", "action_z")
ACTION_DELTA_LABELS = ("dx_m", "dy_m", "dz_m")
TRAINING_INFO_KEYS = (
    "success",
    "succeed",
    "truncated",
    "motion_update_sent",
    "z_offset",
    "plug_port_distance",
    "target_position_error",
    "success_hold_steps_remaining",
    "auto_intervention",
    "auto_intervention_lift_z_error",
    "auto_intervention_align_xy_error",
    "auto_intervention_align_z_error",
    "workspace_safety_clipped",
)


@dataclass(frozen=True)
class DemoSeries:
    title: str
    labels: list[str]
    values: np.ndarray


class DemoViewer:
    """Interactive matplotlib viewer for HIL-SERL transition pickles."""

    def __init__(self, path: Path | str):
        self.path = resolve_demo_path(Path(path).expanduser())
        self.transitions = load_transitions(self.path)
        self.step = 0
        self.image_keys = find_image_keys(self.transitions)
        self.series_groups = build_numeric_series_groups(self.transitions)

        if not self.image_keys:
            raise ValueError(f"No image observations found in {self.path}")
        if not self.series_groups:
            raise ValueError(f"No numeric series found in {self.path}")

        self.fig = plt.figure(figsize=(14, 9))
        self.fig.canvas.manager.set_window_title(str(self.path))
        self.image_axes: list[Axes] = []
        self.image_artists = []
        self.cursor_lines = []
        self.value_texts = []
        self.buttons: list[Button] = []
        self.slider: Slider | None = None
        self._build_layout()
        self._draw_step(0)

    def show(self) -> None:
        plt.show()

    def _build_layout(self) -> None:
        rows = 2 + len(self.series_groups)
        grid = self.fig.add_gridspec(
            rows,
            len(self.image_keys),
            height_ratios=[2.6, 0.16, *([1.15] * len(self.series_groups))],
            hspace=0.62,
            wspace=0.05,
        )

        for column, key in enumerate(self.image_keys):
            ax = self.fig.add_subplot(grid[0, column])
            ax.set_title(key)
            ax.set_xticks([])
            ax.set_yticks([])
            image = extract_image(self.transitions[0], key)
            self.image_artists.append(ax.imshow(image))
            self.image_axes.append(ax)

        slider_ax = self.fig.add_subplot(grid[1, :])
        self.slider = Slider(
            ax=slider_ax,
            label="step",
            valmin=0,
            valmax=len(self.transitions) - 1,
            valinit=0,
            valstep=1,
        )
        self.slider.on_changed(self._on_slider_changed)

        steps = np.arange(len(self.transitions))
        for row, group in enumerate(self.series_groups, start=2):
            ax = self.fig.add_subplot(grid[row, :])
            for label, values in zip(group.labels, group.values.T, strict=True):
                ax.plot(steps, values, linewidth=1.1, label=label)
            ax.set_title(group.title, loc="left", fontsize=10)
            ax.grid(True, alpha=0.25)
            ax.set_xlim(0, max(len(self.transitions) - 1, 1))
            cursor = ax.axvline(0, color="tab:red", linewidth=1.0, alpha=0.85)
            self.cursor_lines.append(cursor)
            text = ax.text(
                0.995,
                0.95,
                "",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=8,
                family="monospace",
                bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none"},
            )
            self.value_texts.append(text)
            legend_columns = min(max(len(group.labels), 1), 6)
            ax.legend(loc="upper left", ncol=legend_columns, fontsize=8)
            if row != rows - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("step")

        previous_ax = self.fig.add_axes([0.80, 0.015, 0.075, 0.035])
        next_ax = self.fig.add_axes([0.885, 0.015, 0.075, 0.035])
        previous_button = Button(previous_ax, "Prev")
        next_button = Button(next_ax, "Next")
        previous_button.on_clicked(lambda _event: self._move_step(-1))
        next_button.on_clicked(lambda _event: self._move_step(1))
        self.buttons.extend([previous_button, next_button])

    def _on_slider_changed(self, value: float) -> None:
        self._draw_step(int(value))

    def _move_step(self, delta: int) -> None:
        next_step = int(np.clip(self.step + delta, 0, len(self.transitions) - 1))
        if self.slider is not None:
            self.slider.set_val(next_step)
        else:
            self._draw_step(next_step)

    def _draw_step(self, step: int) -> None:
        self.step = int(np.clip(step, 0, len(self.transitions) - 1))
        transition = self.transitions[self.step]

        for key, artist, ax in zip(
            self.image_keys,
            self.image_artists,
            self.image_axes,
            strict=True,
        ):
            image = extract_image(transition, key)
            artist.set_data(image)
            ax.set_title(f"{key} | step {self.step}")

        for cursor in self.cursor_lines:
            cursor.set_xdata([self.step, self.step])
        for text, group in zip(self.value_texts, self.series_groups, strict=True):
            values = group.values[self.step]
            text.set_text(format_step_values(group.labels, values))

        self.fig.canvas.draw_idle()


def load_transitions(path: Path) -> list[dict[str, Any]]:
    with path.open("rb") as f:
        data = pkl.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a list of transitions, got {type(data).__name__}")
    if not data:
        raise ValueError(f"No transitions found in {path}")
    return data


def resolve_demo_path(path: Path) -> Path:
    if path.is_file():
        return path
    if path.is_dir():
        candidates = sorted(path.glob("*.pkl"), key=lambda item: item.stat().st_mtime)
        if candidates:
            return candidates[-1]
        raise FileNotFoundError(f"No .pkl demo files found in {path}")
    raise FileNotFoundError(f"Demo path does not exist: {path}")


def find_image_keys(transitions: list[dict[str, Any]]) -> list[str]:
    observations = transitions[0].get("observations", {})
    if not isinstance(observations, Mapping):
        return []

    image_keys = [
        key
        for key in IMAGE_KEYS
        if key in observations and is_image_array(observations[key])
    ]
    image_keys.extend(
        key
        for key, value in observations.items()
        if key not in image_keys and key != "state" and is_image_array(value)
    )
    return image_keys


def is_image_array(value: Any) -> bool:
    array = np.asarray(value)
    if array.ndim == 4:
        array = array[0]
    return array.ndim == 3 and array.shape[-1] in (1, 3, 4)


def extract_image(transition: dict[str, Any], key: str) -> np.ndarray:
    image = np.asarray(transition["observations"][key])
    if image.ndim == 4:
        image = image[0]
    if image.ndim != 3:
        raise ValueError(f"Observation '{key}' is not an image: shape={image.shape}")
    if image.shape[-1] == 1:
        image = image[..., 0]
    if np.issubdtype(image.dtype, np.floating):
        finite_image = image[np.isfinite(image)]
        if finite_image.size and finite_image.max() <= 1.0:
            image = np.clip(image, 0.0, 1.0)
    return image


def build_numeric_series_groups(transitions: list[dict[str, Any]]) -> list[DemoSeries]:
    groups = []

    action_group = build_vector_series(
        "Action (normalized; controller delta = action * 0.003 m)",
        "action",
        [t.get("actions") for t in transitions],
        labels=ACTION_LABELS,
    )
    if action_group is not None:
        groups.append(action_group)

    action_delta_group = build_vector_series(
        "Action Delta (meters per control step)",
        "delta_m",
        [scaled_action(t.get("actions")) for t in transitions],
        labels=ACTION_DELTA_LABELS,
    )
    if action_delta_group is not None:
        groups.append(action_delta_group)

    state_group = build_vector_series(
        "Observation State",
        "state",
        [get_observation_state(t) for t in transitions],
        labels=STATE_LABELS,
    )
    if state_group is not None:
        groups.append(state_group)

    next_state_group = build_vector_series(
        "Next Observation State",
        "next_state",
        [get_next_observation_state(t) for t in transitions],
        labels=STATE_LABELS,
    )
    if next_state_group is not None:
        groups.append(next_state_group)

    train_target_group = build_train_target_series_group(transitions)
    if train_target_group is not None:
        groups.append(train_target_group)

    info_group = build_info_series_group(transitions)
    if info_group is not None:
        groups.append(info_group)

    return groups


def build_train_target_series_group(transitions: list[dict[str, Any]]) -> DemoSeries | None:
    labels: list[str] = []
    columns: list[np.ndarray] = []
    add_scalar_series(labels, columns, "reward", [t.get("rewards") for t in transitions])
    add_scalar_series(labels, columns, "mask", [t.get("masks") for t in transitions])
    add_scalar_series(labels, columns, "done", [t.get("dones") for t in transitions])

    if not columns:
        return None
    return DemoSeries(
        title="Reward / Mask / Done",
        labels=labels,
        values=np.column_stack(columns),
    )


def build_info_series_group(transitions: list[dict[str, Any]]) -> DemoSeries | None:
    labels: list[str] = []
    columns: list[np.ndarray] = []

    for info_key in find_training_info_keys(transitions):
        add_scalar_series(
            labels,
            columns,
            f"info.{info_key}",
            [t.get("infos", {}).get(info_key) for t in transitions],
        )

    if not columns:
        return None
    return DemoSeries(
        title="Selected Info (debug only)",
        labels=labels,
        values=np.column_stack(columns),
    )


def build_vector_series(
    title: str,
    prefix: str,
    values: Sequence[Any],
    *,
    max_dims: int | None = None,
    labels: Sequence[str] | None = None,
) -> DemoSeries | None:
    series_labels: list[str] = []
    columns: list[np.ndarray] = []
    add_vector_series(
        series_labels,
        columns,
        prefix,
        values,
        max_dims=max_dims,
        dim_labels=labels,
    )
    if not columns:
        return None
    return DemoSeries(title=title, labels=series_labels, values=np.column_stack(columns))


def get_observation_state(transition: dict[str, Any]) -> np.ndarray | None:
    observations = transition.get("observations", {})
    return get_state_from_observation_mapping(observations)


def get_next_observation_state(transition: dict[str, Any]) -> np.ndarray | None:
    observations = transition.get("next_observations", {})
    return get_state_from_observation_mapping(observations)


def get_state_from_observation_mapping(observations: Any) -> np.ndarray | None:
    if not isinstance(observations, Mapping) or "state" not in observations:
        return None
    state = np.asarray(observations["state"])
    if state.ndim > 1:
        state = state.reshape(-1, state.shape[-1])[0]
    return state


def scaled_action(action: Any) -> np.ndarray | None:
    array = to_1d_float_array(action)
    if array is None:
        return None
    return array[:3] * np.float32(ACTION_LINEAR_SCALE_M)


def add_vector_series(
    labels: list[str],
    columns: list[np.ndarray],
    prefix: str,
    values: Sequence[Any],
    *,
    max_dims: int | None = None,
    dim_labels: Sequence[str] | None = None,
) -> None:
    arrays = [to_1d_float_array(value) for value in values]
    arrays = [array for array in arrays if array is not None]
    if not arrays:
        return

    width = min(array.shape[0] for array in arrays)
    if max_dims is not None:
        width = min(width, max_dims)
    if width <= 0:
        return

    matrix = []
    for value in values:
        array = to_1d_float_array(value)
        if array is None or array.shape[0] < width:
            matrix.append(np.full(width, np.nan, dtype=np.float32))
        else:
            matrix.append(array[:width])
    matrix_array = np.asarray(matrix, dtype=np.float32)

    for index in range(width):
        if dim_labels is not None and index < len(dim_labels):
            labels.append(str(dim_labels[index]))
        else:
            labels.append(f"{prefix}[{index}]")
        columns.append(matrix_array[:, index])


def add_scalar_series(
    labels: list[str],
    columns: list[np.ndarray],
    label: str,
    values: Sequence[Any],
) -> None:
    column = [to_float(value) for value in values]
    if all(np.isnan(value) for value in column):
        return
    labels.append(label)
    columns.append(np.asarray(column, dtype=np.float32))


def to_1d_float_array(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    array = np.asarray(value)
    if array.dtype == np.bool_:
        array = array.astype(np.float32)
    if not np.issubdtype(array.dtype, np.number):
        return None
    return array.astype(np.float32).reshape(-1)


def find_numeric_info_keys(transitions: list[dict[str, Any]]) -> list[str]:
    keys = set()
    for transition in transitions:
        infos = transition.get("infos", {})
        if isinstance(infos, Mapping):
            keys.update(infos.keys())

    numeric_keys = []
    for key in sorted(keys):
        values = [
            transition.get("infos", {}).get(key)
            for transition in transitions
            if isinstance(transition.get("infos", {}), Mapping)
        ]
        if any(not np.isnan(to_float(value)) for value in values):
            numeric_keys.append(str(key))
    return numeric_keys


def find_training_info_keys(transitions: list[dict[str, Any]]) -> list[str]:
    available_keys = set()
    for transition in transitions:
        infos = transition.get("infos", {})
        if isinstance(infos, Mapping):
            available_keys.update(infos.keys())

    selected = []
    for key in TRAINING_INFO_KEYS:
        if key not in available_keys:
            continue
        values = [
            transition.get("infos", {}).get(key)
            for transition in transitions
            if isinstance(transition.get("infos", {}), Mapping)
        ]
        if any(not np.isnan(to_float(value)) for value in values):
            selected.append(key)
    return selected


def to_float(value: Any) -> float:
    if value is None:
        return float("nan")
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    if isinstance(value, (int, float, np.number)):
        return float(value)
    array = np.asarray(value)
    if array.size == 1 and np.issubdtype(array.dtype, np.number):
        return float(array.reshape(-1)[0])
    return float("nan")


def format_step_values(labels: Sequence[str], values: np.ndarray) -> str:
    pairs = []
    for label, value in zip(labels, values, strict=True):
        if np.isnan(value):
            pairs.append(f"{label}=nan")
        else:
            pairs.append(f"{label}={value:.3g}")
    return "\n".join(pairs[:8])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="View HIL-SERL offline demo pickle images and numeric curves.",
    )
    parser.add_argument(
        "path",
        type=Path,
        help="Path to a demo transition .pkl file, or a directory containing .pkl files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    viewer = DemoViewer(args.path)
    viewer.show()


if __name__ == "__main__":
    main()
