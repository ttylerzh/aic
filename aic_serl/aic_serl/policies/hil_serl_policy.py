from aic_model.policy import (
    GetObservationCallback,
    MoveRobotCallback,
    Policy,
    SendFeedbackCallback,
)
from aic_task_interfaces.msg import Task

from aic_serl.adapters import CartesianVelocityActionAdapter, ObservationAdapter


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

    def insert_cable(
        self,
        task: Task,
        get_observation: GetObservationCallback,
        move_robot: MoveRobotCallback,
        send_feedback: SendFeedbackCallback,
    ) -> bool:
        self.get_logger().info(f"HilSerlPolicy received task: {task.id}")
        send_feedback("HIL-SERL policy scaffold is not wired to a checkpoint yet.")
        return False
