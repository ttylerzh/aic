from aic_model.policy import (
    GetObservationCallback,
    MoveRobotCallback,
    Policy,
    SendFeedbackCallback,
)
from aic_task_interfaces.msg import Task

from aic_serl.adapters import CartesianVelocityActionAdapter, ObservationAdapter
from aic_serl.envs import AICRosGymEnv, AICRosGymEnvConfig
from aic_serl.rewards import SparseSuccessReward


class HilSerlPolicy(Policy):
    """Deployment wrapper for a trained HIL-SERL checkpoint.

    This class is intentionally non-functional until checkpoint loading and
    inference are wired in. It fixes the deployment boundary expected by
    aic_model: ROS Observation in, MotionUpdate out.
    """

    def __init__(self, parent_node):
        super().__init__(parent_node)
        self.observation_adapter = ObservationAdapter()
        self.action_adapter = CartesianVelocityActionAdapter()
        self.smoke_steps = 10
        self.control_hz = 4.0

    def insert_cable(
        self,
        task: Task,
        get_observation: GetObservationCallback,
        move_robot: MoveRobotCallback,
        send_feedback: SendFeedbackCallback,
    ) -> bool:
        self.get_logger().info(f"HilSerlPolicy received task: {task.id}")
        send_feedback("HIL-SERL minimal closed-loop smoke run started.")

        env = AICRosGymEnv(
            node=self._parent_node,
            config=AICRosGymEnvConfig(
                control_hz=self.control_hz,
                max_episode_steps=self.smoke_steps,
            ),
            get_observation=get_observation,
            move_robot=move_robot,
            observation_adapter=self.observation_adapter,
            action_adapter=self.action_adapter,
            reward_fn=SparseSuccessReward(),
        )

        try:
            obs, _ = env.reset()
        except TimeoutError as exc:
            self.get_logger().error(str(exc))
            send_feedback(str(exc))
            return False

        task_success = False
        for step in range(self.smoke_steps):
            action = self._sample_action(obs)
            try:
                obs, reward, terminated, truncated, info = env.step(action)
            except Exception as exc:
                self.get_logger().error(f"HIL-SERL smoke step failed: {exc}")
                send_feedback(f"HIL-SERL smoke step failed: {exc}")
                return False

            if not info.get("motion_update_sent", False):
                send_feedback("HIL-SERL smoke loop failed to send a motion update.")
                return False

            task_success = bool(terminated and reward > 0.0)
            self.get_logger().info(
                f"HIL-SERL smoke step {step + 1}/{self.smoke_steps}: "
                f"reward={reward:.3f}"
            )
            send_feedback(
                f"HIL-SERL smoke step {step + 1}/{self.smoke_steps}: "
                f"reward={reward:.3f}"
            )
            if terminated or truncated:
                break

        if task_success:
            send_feedback("HIL-SERL minimal loop reported task success.")
        else:
            send_feedback("HIL-SERL minimal loop completed; smoke check passed.")
        return True

    def _sample_action(self, obs: dict):
        """Zero action placeholder until checkpoint inference is wired in."""

        del obs
        return [0.0] * 6
