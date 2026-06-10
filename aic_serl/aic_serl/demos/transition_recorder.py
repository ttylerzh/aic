from __future__ import annotations

from dataclasses import dataclass, field
import copy
import datetime as dt
from pathlib import Path
import pickle as pkl
from typing import Any

import numpy as np


def make_hilserl_transition(
    *,
    observation: dict,
    action: np.ndarray,
    next_observation: dict,
    reward: float,
    done: bool,
    info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the transition dict used by upstream HIL-SERL demo pickles."""

    done = bool(done)
    return copy.deepcopy(
        {
            "observations": add_obs_horizon(observation),
            "actions": np.asarray(action, dtype=np.float32),
            "next_observations": add_obs_horizon(next_observation),
            "rewards": float(reward),
            "masks": np.float32(1.0 - float(done)),
            "dones": done,
            "infos": info or {},
        }
    )


def add_obs_horizon(observation: dict) -> dict:
    """Match upstream ChunkingWrapper(obs_horizon=1) demo observation shape."""

    result = {}
    for key, value in observation.items():
        array = np.asarray(value)
        if key == "state":
            result[key] = array[None] if array.ndim == 1 else array
        else:
            result[key] = array[None] if array.ndim == 3 else array
    return result


@dataclass
class HilSerlDemoRecorder:
    """Accumulates and saves upstream-compatible HIL-SERL demo transitions."""

    output_dir: Path | str = Path("demo_data")
    exp_name: str = "aic_cable_insertion"
    transitions: list[dict[str, Any]] = field(default_factory=list)

    def append(
        self,
        *,
        observation: dict,
        action: np.ndarray,
        next_observation: dict,
        reward: float,
        done: bool,
        info: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        transition = make_hilserl_transition(
            observation=observation,
            action=action,
            next_observation=next_observation,
            reward=reward,
            done=done,
            info=info,
        )
        self.transitions.append(transition)
        return transition

    def save(self, *, demos_count: int = 1) -> Path:
        output_dir = Path(self.output_dir).expanduser()
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        path = output_dir / f"{self.exp_name}_{demos_count}_demos_{timestamp}.pkl"
        with path.open("wb") as f:
            pkl.dump(self.transitions, f)
        return path
