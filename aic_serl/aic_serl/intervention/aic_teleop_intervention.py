import numpy as np


class AicTeleopIntervention:
    """Placeholder for replacing policy actions with human teleop actions."""

    def maybe_replace(self, action: np.ndarray) -> tuple[np.ndarray, bool]:
        return action, False
