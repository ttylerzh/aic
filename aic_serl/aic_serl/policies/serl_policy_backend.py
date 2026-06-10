from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class HilSerlPolicyBackend:
    """Shared checkpoint/inference boundary for train and eval AIC policies."""

    checkpoint_path: Path | None = None
    action_dim: int = 6
    checkpoint: Any = None
    checkpoint_loaded: bool = False

    @classmethod
    def from_environment(cls, *, action_dim: int = 6) -> "HilSerlPolicyBackend":
        checkpoint = (
            os.environ.get("AIC_SERL_CHECKPOINT_PATH")
            or os.environ.get("AIC_SERL_CHECKPOINT")
        )
        return cls(
            checkpoint_path=Path(checkpoint).expanduser() if checkpoint else None,
            action_dim=action_dim,
        )

    def load(self, logger=None) -> None:
        if self.checkpoint_path is None:
            self._log(
                logger,
                "AIC_SERL_CHECKPOINT_PATH is not set; using zero-action smoke policy.",
            )
            return

        if not self.checkpoint_path.exists():
            self._log(
                logger,
                f"Checkpoint path does not exist yet: {self.checkpoint_path}. "
                "Using zero-action smoke policy.",
            )
            return

        try:
            from flax.training import checkpoints

            self.checkpoint = checkpoints.restore_checkpoint(
                str(self.checkpoint_path.resolve()), target=None
            )
            self.checkpoint_loaded = self.checkpoint is not None
        except Exception as exc:
            self._log(
                logger,
                f"Unable to restore checkpoint {self.checkpoint_path}: {exc}. "
                "Using zero-action smoke policy.",
            )
            return

        if self.checkpoint_loaded:
            self._log(logger, f"Restored HIL-SERL checkpoint: {self.checkpoint_path}")
        else:
            self._log(
                logger,
                f"No checkpoint found under {self.checkpoint_path}; "
                "using zero-action smoke policy.",
            )

    def sample_action(self, obs: dict) -> np.ndarray:
        del obs
        # TODO: Replace this with SERL agent.sample_actions once agent creation is wired.
        return np.zeros(self.action_dim, dtype=np.float32)

    @staticmethod
    def _log(logger, message: str) -> None:
        if logger is not None and hasattr(logger, "info"):
            logger.info(message)
