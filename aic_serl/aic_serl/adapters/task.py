from aic_task_interfaces.msg import Task


class TaskAdapter:
    """Keeps task conditioning isolated from the observation adapter."""

    def to_dict(self, task: Task) -> dict[str, str | int]:
        return {
            "id": task.id,
            "cable_type": task.cable_type,
            "cable_name": task.cable_name,
            "plug_type": task.plug_type,
            "plug_name": task.plug_name,
            "port_type": task.port_type,
            "port_name": task.port_name,
            "target_module_name": task.target_module_name,
            "time_limit": int(task.time_limit),
        }
