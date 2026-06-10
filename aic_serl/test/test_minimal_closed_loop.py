import unittest
import importlib
import inspect

import numpy as np
from aic_model_interfaces.msg import Observation
from geometry_msgs.msg import Quaternion
from sensor_msgs.msg import Image

from aic_serl.adapters import CartesianVelocityActionAdapter, ObservationAdapter
from aic_serl.envs import AICRosGymEnv, AICRosGymEnvConfig, FakeAICEnv
from aic_serl.policies import HilSerlPolicy
from aic_serl.rewards import SparseSuccessReward


def make_image(width=4, height=3, value=7):
    image = Image()
    image.height = height
    image.width = width
    image.encoding = "rgb8"
    image.step = width * 3
    image.data = np.full((height, width, 3), value, dtype=np.uint8).reshape(-1).tolist()
    return image


def make_observation():
    observation = Observation()
    observation.left_image = make_image(value=1)
    observation.center_image = make_image(value=2)
    observation.right_image = make_image(value=3)

    observation.controller_state.tcp_pose.position.x = 0.1
    observation.controller_state.tcp_pose.position.y = 0.2
    observation.controller_state.tcp_pose.position.z = 0.3
    observation.controller_state.tcp_pose.orientation = Quaternion(
        x=0.0, y=0.0, z=0.0, w=1.0
    )
    observation.controller_state.tcp_velocity.linear.x = 0.4
    observation.controller_state.tcp_velocity.linear.y = 0.5
    observation.controller_state.tcp_velocity.linear.z = 0.6
    observation.controller_state.tcp_velocity.angular.x = 0.7
    observation.controller_state.tcp_velocity.angular.y = 0.8
    observation.controller_state.tcp_velocity.angular.z = 0.9
    observation.controller_state.tcp_error = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

    observation.wrist_wrench.wrench.force.x = 1.0
    observation.wrist_wrench.wrench.force.y = 2.0
    observation.wrist_wrench.wrench.force.z = 3.0
    observation.wrist_wrench.wrench.torque.x = 4.0
    observation.wrist_wrench.wrench.torque.y = 5.0
    observation.wrist_wrench.wrench.torque.z = 6.0

    observation.joint_states.position = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    return observation


class MinimalClosedLoopTest(unittest.TestCase):
    def test_policy_loader_compatible_module_exists(self):
        module = importlib.import_module("aic_serl.policies.HilSerlPolicy")

        self.assertTrue(hasattr(module, "HilSerlPolicy"))
        self.assertTrue(inspect.isclass(module.HilSerlPolicy))

    def test_observation_adapter_outputs_serl_contract(self):
        adapter = ObservationAdapter()

        obs = adapter.to_serl(make_observation())
        flat_obs = adapter.to_serl_flat(make_observation())

        self.assertEqual(obs["images"]["left"].shape, (128, 128, 3))
        self.assertEqual(obs["images"]["center"].dtype, np.uint8)
        self.assertEqual(obs["state"]["tcp_pose"].shape, (7,))
        self.assertEqual(obs["state"]["joint_pos"].shape, (6,))
        self.assertEqual(flat_obs["state"].shape, (31,))
        self.assertEqual(flat_obs["left"].shape, (128, 128, 3))

    def test_action_adapter_clips_and_scales_velocity_command(self):
        adapter = CartesianVelocityActionAdapter(linear_scale=0.1, angular_scale=1.0)
        clock = type("ClockStub", (), {"now": lambda self: TimeStub()})()

        motion_update = adapter.to_motion_update(
            np.array([2.0, -2.0, 0.5, 0.25, -0.25, 3.0], dtype=np.float32),
            clock,
        )

        self.assertAlmostEqual(motion_update.velocity.linear.x, 0.1)
        self.assertAlmostEqual(motion_update.velocity.linear.y, -0.1)
        self.assertAlmostEqual(motion_update.velocity.linear.z, 0.05)
        self.assertAlmostEqual(motion_update.velocity.angular.z, 1.0)
        self.assertEqual(len(motion_update.target_stiffness), 36)
        self.assertEqual(len(motion_update.target_damping), 36)

    def test_callback_env_reset_step_and_truncate(self):
        observations = [make_observation(), make_observation()]
        sent_motion_updates = []

        def get_observation():
            return observations[min(len(sent_motion_updates), len(observations) - 1)]

        def move_robot(motion_update=None, joint_motion_update=None):
            self.assertIsNotNone(motion_update)
            self.assertIsNone(joint_motion_update)
            sent_motion_updates.append(motion_update)
            return True

        env = AICRosGymEnv(
            config=AICRosGymEnvConfig(control_hz=0.0, max_episode_steps=1),
            get_observation=get_observation,
            move_robot=move_robot,
            reward_fn=SparseSuccessReward(),
            sleep_fn=lambda _: None,
        )

        obs, info = env.reset()
        self.assertIn("state", obs)
        self.assertEqual(info["episode_step"], 0)

        obs, reward, terminated, truncated, info = env.step(np.zeros(6))
        self.assertEqual(reward, 0.0)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertTrue(info["motion_update_sent"])
        self.assertEqual(info["episode"]["l"], 1)
        self.assertEqual(len(sent_motion_updates), 1)

    def test_fake_env_matches_flat_serl_observation_space(self):
        env = FakeAICEnv()
        obs, _ = env.reset(seed=0)

        self.assertEqual(obs["state"].shape, (31,))
        self.assertEqual(obs["left"].shape, (128, 128, 3))
        self.assertEqual(env.action_space.shape, (6,))

    def test_hil_serl_policy_smoke_success_means_loop_completed(self):
        parent_node = ParentNodeStub()
        policy = HilSerlPolicy(parent_node)
        policy.smoke_steps = 2
        policy.control_hz = 0.0
        sent_motion_updates = []
        feedback = []

        def move_robot(motion_update=None, joint_motion_update=None):
            self.assertIsNotNone(motion_update)
            self.assertIsNone(joint_motion_update)
            sent_motion_updates.append(motion_update)
            return True

        result = policy.insert_cable(
            task=TaskStub(),
            get_observation=make_observation,
            move_robot=move_robot,
            send_feedback=feedback.append,
        )

        self.assertTrue(result)
        self.assertEqual(len(sent_motion_updates), 2)
        self.assertIn("smoke check passed", feedback[-1])


class TimeStub:
    def to_msg(self):
        stamp = type("Stamp", (), {})()
        stamp.sec = 0
        stamp.nanosec = 0
        return stamp


class LoggerStub:
    def info(self, message):
        pass

    def error(self, message):
        pass


class ParentNodeStub:
    def get_logger(self):
        return LoggerStub()

    def get_clock(self):
        return ClockStub()


class ClockStub:
    def now(self):
        return TimeStub()

    def sleep_for(self, duration):
        pass


class TaskStub:
    id = "task_1"


if __name__ == "__main__":
    unittest.main()
