class SparseSuccessReward:
    """Minimal reward interface used by the Gym environment scaffold."""

    def __call__(self, observation: dict, info: dict | None = None) -> tuple[float, bool]:
        info = info or {}
        success = bool(info.get("success", False))
        return float(success), success
