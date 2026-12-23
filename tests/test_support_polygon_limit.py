"""Tests for support_polygon_limit.py."""

from typing import Any

import mujoco
import numpy as np
from absl.testing import absltest

from mink import ComTask, Configuration, solve_ik
from mink.exceptions import InvalidFrame, LimitDefinitionError
from mink.limits import SupportPolygonLimit


class TestSupportPolygonLimit(absltest.TestCase):
    """Test the support polygon limit."""

    def test_invalid_definitions_raise(self):
        model = mujoco.MjModel.from_xml_string(
            """
            <mujoco>
              <worldbody>
                <body name="robot">
                  <joint type="slide" axis="1 0 0"/>
                  <geom type="sphere" size=".05" mass="1"/>
                </body>
                <body name="massless" pos="1 0 0"/>
              </worldbody>
            </mujoco>
            """
        )
        A, b = np.eye(2), np.ones(2)
        cases: list[tuple[tuple, dict[str, Any]]] = [
            ((np.ones((2, 3)), b), {}),
            ((np.zeros((0, 2)), np.zeros(0)), {}),
            ((A, np.ones(3)), {}),
            (([[np.nan, 0.0], [0.0, 1.0]], b), {}),
            (([[0.0, 0.0], [0.0, 1.0]], b), {}),
            ((A, b), {"margin": np.inf}),
            ((A, b), {"gain": 0.0}),
            ((A, b), {"gain": 1.5}),
            ((A, b), {"subtree_body": "missing"}),
            ((A, b), {"subtree_body": 99}),
            ((A, b), {"subtree_body": "massless"}),
        ]
        for args, kwargs in cases:
            with self.assertRaises(LimitDefinitionError, msg=f"{args} {kwargs}"):
                SupportPolygonLimit(model, "world", "body", *args, **kwargs)
        for vertices in (
            [[0, 0], [1, 0], [2, 0]],
            [[0, 0], [0.1, 0.3], [0.3, 0.9]],  # Collinear up to rounding.
            [[0, 0, 0]],
            [[np.inf, 0]],
        ):
            with self.assertRaises(LimitDefinitionError, msg=f"{vertices}"):
                SupportPolygonLimit.from_vertices(model, "world", "body", vertices)
        with self.assertRaises(InvalidFrame):
            SupportPolygonLimit(model, "missing", "site", A, b)

    def test_from_vertices_is_the_convex_hull(self):
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body><joint type="slide"/>'
            '<geom size=".1" mass="1"/></body></worldbody></mujoco>'
        )
        square = np.array([[0.2, 0.2], [-0.2, 0.2], [-0.2, -0.2], [0.2, -0.2]])
        points = np.random.default_rng(0).uniform(-0.3, 0.3, (200, 2))
        inside = np.all(np.abs(points) <= 0.2, axis=1)
        # Either winding, with an interior point and repeated vertices.
        for vertices in (square, square[::-1], np.vstack([square, [0, 0]] * 2)):
            limit = SupportPolygonLimit.from_vertices(model, "world", "body", vertices)
            self.assertEqual(limit.A.shape, (4, 2))
            np.testing.assert_allclose(np.linalg.norm(limit.A, axis=1), 1.0)
            np.testing.assert_array_equal(
                np.all(points @ limit.A.T <= limit.b, axis=1), inside
            )
        triangle = [[0.3, 0.3], [-0.4, -0.1], [-0.1, -0.4]]
        # 0.1 + 0.2 is one rounding step above 0.3.
        copied = [*triangle, [0.1 + 0.2, 0.1 + 0.2]]
        expected = SupportPolygonLimit.from_vertices(model, "world", "body", triangle)
        limit = SupportPolygonLimit.from_vertices(model, "world", "body", copied)
        np.testing.assert_allclose(limit.A, expected.A, atol=1e-8)
        np.testing.assert_allclose(limit.b, expected.b, atol=1e-8)

    def test_polygon_moves_with_a_planar_base(self):
        model = mujoco.MjModel.from_xml_string(
            """
            <mujoco>
              <worldbody>
                <body name="base">
                  <joint type="slide" axis="1 0 0"/>
                  <joint type="slide" axis="0 1 0"/>
                  <joint type="hinge" axis="0 0 1"/>
                  <geom type="box" size=".2 .2 .05" mass="10"/>
                  <site name="support"/>
                  <body pos="0 0 .05">
                    <joint type="hinge" axis="0 1 0"/>
                    <geom type="capsule" fromto="0 0 0 0 0 .5" size=".03" mass="2"/>
                  </body>
                </body>
              </worldbody>
            </mujoco>
            """
        )
        # Unnormalized rows: b - A p must still be a distance in meters.
        limit = SupportPolygonLimit(
            model,
            "support",
            "site",
            A=[[2, 0], [-2, 0], [0, 3], [0, -3]],
            b=[0.4, 0.4, 0.6, 0.6],
            margin=0.05,
            gain=0.5,
        )
        configuration = Configuration(model)
        for base in ([0.0, 0.0, 0.0], [1.0, -2.0, 0.7]):
            configuration.update(np.array([*base, 0.0]))
            np.testing.assert_allclose(limit.compute_distances(configuration), 0.2)
        configuration.update(np.array([1.0, -2.0, 0.7, 0.4]))
        G = limit.compute_qp_inequalities(configuration, 0.1).G
        assert G is not None
        np.testing.assert_allclose(G[:, :3], 0.0, atol=1e-12)
        self.assertGreater(np.abs(G[:, 3]).max(), 0.01)

    def test_jacobian_matches_finite_differences(self):
        model = mujoco.MjModel.from_xml_string(
            """
            <mujoco>
              <worldbody>
                <body name="torso" pos="0 0 1">
                  <freejoint/>
                  <geom type="box" size=".1 .1 .2" mass="5"/>
                  <geom name="foot" type="box" size=".05 .05 .01" pos=".05 0 -.2"
                        euler="10 20 30" mass=".1"/>
                  <site name="hip" pos="0 .05 -.1" euler="0 15 0"/>
                  <body name="arm" pos="0 .1 .1">
                    <joint type="hinge" axis="0 1 0"/>
                    <geom type="capsule" fromto="0 0 0 .4 0 0" size=".03" mass="1"/>
                  </body>
                </body>
              </worldbody>
            </mujoco>
            """
        )
        rng = np.random.default_rng(1)
        q0 = np.zeros(model.nq)
        q0[:3] = [0.2, -0.3, 1.0]
        q0[3:7] = rng.normal(size=4)
        q0[3:7] /= np.linalg.norm(q0[3:7])
        q0[7] = 0.4
        square = [[0.2, 0.2], [-0.2, 0.2], [-0.2, -0.2], [0.2, -0.2]]
        configuration = Configuration(model, q0)
        eps = 1e-6
        for frame_name, frame_type in [
            ("world", "body"),
            ("arm", "body"),
            ("foot", "geom"),
            ("hip", "site"),
        ]:
            limit = SupportPolygonLimit.from_vertices(
                model, frame_name, frame_type, square
            )
            configuration.update(q0)
            G = limit.compute_qp_inequalities(configuration, 0.1).G
            assert G is not None
            for _ in range(3):
                dq = rng.uniform(-1.0, 1.0, model.nv)
                d = []
                for sign in (1.0, -1.0):
                    q = q0.copy()
                    mujoco.mj_integratePos(model, q, sign * dq, eps)
                    configuration.update(q)
                    d.append(limit.compute_distances(configuration))
                np.testing.assert_allclose(
                    (d[0] - d[1]) / (2 * eps), -G @ dq, atol=1e-8
                )

    def test_solve_ik_stops_retreats_or_holds_at_the_margin(self):
        # A fixed body and a cart on a rail: the CoM's x is q / 2, linear in q.
        model = mujoco.MjModel.from_xml_string(
            """
            <mujoco>
              <worldbody>
                <body>
                  <geom type="sphere" size=".05" mass="1"/>
                  <body>
                    <joint type="slide" axis="1 0 0"/>
                    <geom type="sphere" size=".05" mass="1"/>
                  </body>
                </body>
              </worldbody>
            </mujoco>
            """
        )
        square = [[0.2, 0.2], [-0.2, 0.2], [-0.2, -0.2], [0.2, -0.2]]
        # (start q, CoM target x, clamp_violated, CoM x after one step).
        for q, target, clamp, expected in [
            (0.0, 1.0, False, 0.15),  # Stops at the margin.
            (0.5, 0.25, False, 0.15),  # Starts 0.1 m past it and retreats.
            (0.5, 0.25, True, 0.25),  # May stay where it is.
            (0.5, 1.0, True, 0.25),  # But may not get worse.
        ]:
            configuration = Configuration(model, np.array([q]))
            limit = SupportPolygonLimit.from_vertices(
                model, "world", "body", square, margin=0.05, clamp_violated=clamp
            )
            task = ComTask(cost=1.0)
            task.set_target(np.array([target, 0.0, 0.0]))
            vel = solve_ik(configuration, [task], 1.0, "daqp", limits=[limit])
            configuration.integrate_inplace(vel, 1.0)
            self.assertAlmostEqual(
                configuration.data.subtree_com[1][0], expected, places=6
            )


if __name__ == "__main__":
    absltest.main()
