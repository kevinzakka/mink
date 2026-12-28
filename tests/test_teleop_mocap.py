"""Tests for keyboard teleoperation of mocap bodies."""

import mujoco
import numpy as np
from absl.testing import absltest, parameterized

from mink.contrib import TeleopMocap, keycodes


class TestTeleopMocap(parameterized.TestCase):
    def setUp(self):
        super().setUp()
        self.model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body name="target" mocap="true"/></worldbody></mujoco>'
        )
        self.data = mujoco.MjData(self.model)
        self.teleop = TeleopMocap(self.data)
        self.teleop(keycodes.KEY_9)

    @parameterized.parameters((1, 0, 0, 1), (0, 0, 0, 0))
    def test_translation_follows_local_axis(self, w, x, y, z):
        self.data.mocap_quat[0] = [w, x, y, z]
        mujoco.mj_forward(self.model, self.data)
        local_x = self.data.body("target").xmat.reshape(3, 3)[:, 0]
        self.teleop(keycodes.KEY_UP)
        np.testing.assert_allclose(
            self.data.mocap_pos[0], self.teleop.m_step_size * local_x, atol=1e-12
        )
        np.testing.assert_array_equal(self.data.mocap_quat[0], [w, x, y, z])

    def test_rotation_from_zero_quaternion(self):
        self.data.mocap_quat[0] = 0
        self.teleop(keycodes.KEY_PERIOD)
        self.teleop(keycodes.KEY_UP)
        half_angle = np.deg2rad(self.teleop.m_rotation_step) / 2
        np.testing.assert_allclose(
            self.data.mocap_quat[0], [np.cos(half_angle), np.sin(half_angle), 0, 0]
        )


if __name__ == "__main__":
    absltest.main()
