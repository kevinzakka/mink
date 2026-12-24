"""Tests for collision_avoidance_limit.py."""

import itertools
from unittest import mock

import mujoco
import numpy as np
from absl.testing import absltest
from robot_descriptions.loaders.mujoco import load_robot_description

from mink import SE3, Configuration, FrameTask, solve_ik
from mink.exceptions import LimitDefinitionError
from mink.limits import CollisionAvoidanceLimit
from mink.limits.collision_avoidance_limit import compute_contact_normal_jacobian
from mink.utils import get_body_geom_ids


def _keep_all_boxes(data, near, margin):
    """Stand-in for the box stage that culls nothing."""
    del data, margin  # Unused.
    return np.ones(near.size, dtype=bool)


class TestCollisionAvoidanceLimit(absltest.TestCase):
    """Test collision avoidance limit."""

    @classmethod
    def setUpClass(cls):
        cls.model = load_robot_description("ur5e_mj_description")

    def setUp(self):
        self.configuration = Configuration(self.model)
        self.configuration.update_from_keyframe("home")

    def test_geom_pairs_strings(self):
        xml_str = """
        <mujoco>
          <worldbody>
            <body>
              <joint type="ball" name="ball"/>
              <geom name="g1" type="sphere" size=".1" mass=".1"/>
              <body>
                <joint type="hinge" name="hinge" range="0 1.57"/>
                <geom name="g2" type="sphere" size=".1" mass=".1"/>
              </body>
            </body>
            <body>
              <joint type="hinge" name="hinge2" range="0 1.57"/>
              <geom name="g3" type="sphere" size=".1" mass=".1"/>
            </body>
          </worldbody>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(xml_str)
        limit = CollisionAvoidanceLimit(model=model, geom_pairs=[(["g1"], ["g3"])])
        self.assertListEqual(limit.geom_id_pairs, [(0, 2)])

    def test_geom_pairs_deduplication(self):
        """Test that duplicate geom pairs are deduplicated."""
        xml_str = """
        <mujoco>
          <worldbody>
            <body>
              <joint type="ball" name="ball"/>
              <geom name="g1" type="sphere" size=".1" mass=".1"/>
              <body>
                <joint type="hinge" name="hinge" range="0 1.57"/>
                <geom name="g2" type="sphere" size=".1" mass=".1"/>
              </body>
            </body>
            <body>
              <joint type="hinge" name="hinge2" range="0 1.57"/>
              <geom name="g3" type="sphere" size=".1" mass=".1"/>
            </body>
          </worldbody>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(xml_str)

        # Case 1: Duplicate collision pairs.
        limit = CollisionAvoidanceLimit(
            model=model, geom_pairs=[(["g1"], ["g3"]), (["g1"], ["g3"])]
        )
        # Should have only one pair (0, 2), not two.
        self.assertListEqual(limit.geom_id_pairs, [(0, 2)])
        self.assertEqual(len(limit.geom_id_pairs), 1)

        # Case 2: Overlapping geom groups that produce duplicate pairs.
        limit = CollisionAvoidanceLimit(
            model=model, geom_pairs=[(["g1", "g2"], ["g3"]), (["g1"], ["g3"])]
        )
        # Should deduplicate the (0, 2) pair that appears from both collision pairs.
        self.assertEqual(len(limit.geom_id_pairs), 2)  # (0, 2) and (1, 2)
        self.assertIn((0, 2), limit.geom_id_pairs)
        self.assertIn((1, 2), limit.geom_id_pairs)

        # Case 3: Reversed order should also be deduplicated.
        limit = CollisionAvoidanceLimit(
            model=model, geom_pairs=[(["g1"], ["g3"]), (["g3"], ["g1"])]
        )
        # Both should produce (0, 2) due to min/max normalization.
        self.assertListEqual(limit.geom_id_pairs, [(0, 2)])
        self.assertEqual(len(limit.geom_id_pairs), 1)

    def test_world_geoms_pair_with_top_level_bodies(self):
        xml_str = """
        <mujoco>
          <worldbody>
            <geom name="floor" type="plane" size="5 5 .1"/>
            <body name="torso" pos="0 0 .5">
              <freejoint/>
              <geom name="torso" type="sphere" size=".1"/>
              <body pos=".3 0 0">
                <joint type="hinge" axis="0 1 0"/>
                <geom name="arm" type="sphere" size=".05"/>
              </body>
            </body>
          </worldbody>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(xml_str)
        floor, torso, arm = (model.geom(n).id for n in ("floor", "torso", "arm"))
        limit = CollisionAvoidanceLimit(
            model,
            geom_pairs=[(["torso", "arm"], ["floor"]), (["torso"], ["arm"])],
            collision_detection_distance=1.0,
        )
        self.assertCountEqual(limit.geom_id_pairs, [(floor, torso), (floor, arm)])

    def test_parent_child_filter_follows_filterparent_flag(self):
        xml_str = """
        <mujoco>
          <worldbody>
            <body name="base">
              <geom name="base" type="box" size=".05 .05 .05"/>
              <body name="link1" pos="0 0 .1">
                <joint axis="0 1 0"/>
                <geom name="link1" type="capsule" fromto="0 0 0 0 0 .3" size=".03"/>
                <body name="link2" pos="0 0 .3">
                  <joint axis="0 1 0"/>
                  <geom name="link2" type="capsule" fromto="0 0 0 0 0 .3" size=".03"/>
                  <body pos="0 0 .3">
                    <geom name="tool" type="box" size=".08 .02 .02"/>
                  </body>
                </body>
              </body>
            </body>
          </worldbody>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(xml_str)
        base, link1, link2, tool = (
            model.geom(n).id for n in ("base", "link1", "link2", "tool")
        )
        geom_pairs = [(["link1"], ["link2", "tool"]), (["base"], ["tool"])]

        limit = CollisionAvoidanceLimit(model, geom_pairs)
        self.assertCountEqual(limit.geom_id_pairs, [(base, tool)])

        model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_FILTERPARENT
        limit = CollisionAvoidanceLimit(model, geom_pairs)
        self.assertCountEqual(
            limit.geom_id_pairs, [(base, tool), (link1, link2), (link1, tool)]
        )

    def test_dimensions(self):
        g1 = get_body_geom_ids(self.model, self.model.body("wrist_2_link").id)
        g2 = get_body_geom_ids(self.model, self.model.body("upper_arm_link").id)

        bound_relaxation = -1e-3
        limit = CollisionAvoidanceLimit(
            model=self.model,
            geom_pairs=[(g1, g2)],
            bound_relaxation=bound_relaxation,
        )

        # Check that non-colliding geoms are correctly filtered out and that we have
        # the right number of max expected contacts.
        g1_coll = [
            g
            for g in g1
            if self.model.geom_conaffinity[g] != 0 and self.model.geom_contype[g] != 0
        ]
        g2_coll = [
            g
            for g in g2
            if self.model.geom_conaffinity[g] != 0 and self.model.geom_contype[g] != 0
        ]
        expected_max_num_contacts = len(list(itertools.product(g1_coll, g2_coll)))
        self.assertEqual(limit.max_num_contacts, expected_max_num_contacts)

        G, h = limit.compute_qp_inequalities(self.configuration, 1e-3)
        assert G is not None and h is not None

        # The upper bound should always be >= relaxation bound.
        self.assertTrue(np.all(h >= bound_relaxation))

        # Check that the inequality constraint dimensions are valid.
        self.assertEqual(G.shape, (expected_max_num_contacts, self.model.nv))
        self.assertEqual(h.shape, (expected_max_num_contacts,))

    def test_throws_error_if_gain_invalid(self):
        for gain in (0.0, -1.0, 1.1):
            with self.subTest(gain=gain):
                with self.assertRaises(LimitDefinitionError):
                    CollisionAvoidanceLimit(self.model, geom_pairs=[], gain=gain)

    def test_detection_distance_must_exceed_minimum_distance(self):
        for detection in (0.05, 0.01, float("nan")):
            with self.subTest(detection=detection):
                with self.assertRaises(LimitDefinitionError):
                    CollisionAvoidanceLimit(
                        model=self.model,
                        geom_pairs=[],
                        minimum_distance_from_collisions=0.05,
                        collision_detection_distance=detection,
                    )

    def test_contact_normal_jac_matches_mujoco(self):
        model = load_robot_description("ur5e_mj_description")
        nv = model.nv

        # Options necessary to obtain separation normal + dense matrices.
        model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        model.opt.jacobian = mujoco.mjtJacobian.mjJAC_DENSE

        # Remove unnecessary constraints.
        model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_EQUALITY
        model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_FRICTIONLOSS
        model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_LIMIT

        # Set contact dimensionality to 1 (normals only).
        model.geom_condim[:] = 1

        data = mujoco.MjData(model)

        # Handcrafted qpos with multiple contacts.
        qpos_coll = np.asarray([-1.5708, -1.5708, 3.01632, -1.5708, -1.5708, 0])
        data.qpos = qpos_coll
        mujoco.mj_forward(model, data)
        self.assertGreater(data.ncon, 1)

        for i in range(data.ncon):
            # Get MuJoCo's contact normal jacobian.
            contact = data.contact[i]
            start_idx = contact.efc_address * nv
            end_idx = start_idx + nv
            efc_J = data.efc_J[start_idx:end_idx]

            # Compute the contact Jacobian manually.
            normal_dir = contact.frame[:3]
            dist = contact.dist
            fromto = np.empty(6, dtype=np.float64)
            fromto[3:] = contact.pos - 0.5 * dist * normal_dir
            fromto[:3] = contact.pos + 0.5 * dist * normal_dir
            jac = compute_contact_normal_jacobian(
                model,
                data,
                contact.geom1,
                contact.geom2,
                fromto,
                np.empty(3),
                np.empty((3, nv)),
                np.empty((3, nv)),
            )

            np.testing.assert_allclose(jac, efc_J, atol=1e-7)

    def test_qp_upper_bound_branches_with_active_contact(self):
        """Exercise both upper-bound branches with an active contact.

        We place two touching spheres (hi_bound_dist=0) and use a large detection
        distance so the contact is active. With a positive minimum_distance, h equals
        the bound_relaxation (else branch); with a negative minimum_distance, h exceeds
        the relaxation (if branch). G remains identical across both runs.
        """
        xml = """
        <mujoco>
        <worldbody>
            <body name="left">
            <joint type="free"/>
            <geom name="gL" type="sphere" size="0.01" pos="0 0 0"/>
            </body>
            <body name="right">
            <joint type="free"/>
            <geom name="gR" type="sphere" size="0.01" pos="0.02 0 0"/>
            </body>
        </worldbody>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(xml)
        cfg = Configuration(model)
        cfg.update(np.zeros(model.nq))

        detect = 0.5
        dt = 1e-3

        # hi_bound_dist (0) <= minimum_distance_from_collisions (positive).
        limit_else = CollisionAvoidanceLimit(
            model=model,
            geom_pairs=[(["gL"], ["gR"])],
            collision_detection_distance=detect,
            minimum_distance_from_collisions=5e-4,  # 0 <= 5e-4 -> else
            bound_relaxation=1e-4,
        )
        G_else, h_else = limit_else.compute_qp_inequalities(cfg, dt)
        assert G_else is not None and h_else is not None

        # All rows that correspond to the active pair should be exactly the relaxation.
        self.assertGreater(h_else.size, 0)
        self.assertTrue(np.any(np.isfinite(h_else)))
        self.assertTrue(np.all(h_else[np.isfinite(h_else)] >= 1e-4 - 1e-12))

        # hi_bound_dist (0) > minimum_distance_from_collisions (negative).
        limit_if = CollisionAvoidanceLimit(
            model=model,
            geom_pairs=[(["gL"], ["gR"])],
            collision_detection_distance=detect,
            minimum_distance_from_collisions=-5e-3,  # 0 > -5e-3 -> if
            bound_relaxation=1e-4,
            gain=0.85,
        )
        G_if, h_if = limit_if.compute_qp_inequalities(cfg, dt)
        assert G_if is not None and h_if is not None

        # h should be strictly larger than relaxation now (gain*dist + relaxation)
        self.assertGreater(h_if.size, 0)
        self.assertTrue(np.any(h_if[np.isfinite(h_if)] > 1e-4 + 1e-12))

        # G should be identical for the same geometry, only h changes.
        self.assertEqual(G_else.shape, G_if.shape)
        np.testing.assert_allclose(G_else, G_if, atol=0, rtol=0)

    def test_step_closes_gain_fraction_of_gap_independent_of_dt(self):
        xml = """
        <mujoco>
          <worldbody>
            <body>
              <joint type="slide" axis="0 1 0"/>
              <geom name="wall" type="sphere" size="0.1"/>
            </body>
            <body pos="0.25 0 0">
              <joint type="slide" axis="1 0 0"/>
              <geom name="ball" type="sphere" size="0.1"/>
              <site name="center"/>
            </body>
          </worldbody>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(xml)
        wall, ball = model.geom("wall").id, model.geom("ball").id
        gain, min_dist = 0.85, 0.005
        limit = CollisionAvoidanceLimit(
            model,
            geom_pairs=[(["ball"], ["wall"])],
            gain=gain,
            minimum_distance_from_collisions=min_dist,
            collision_detection_distance=0.1,
        )
        task = FrameTask("center", "site", position_cost=1.0, orientation_cost=0.0)
        task.set_target(SE3.identity())
        fromto = np.empty(6)
        for dt in (1.0, 1e-1, 1e-2, 1e-3):
            with self.subTest(dt=dt):
                configuration = Configuration(model)
                gap = mujoco.mj_geomDistance(
                    model, configuration.data, ball, wall, 1.0, fromto
                )
                velocity = solve_ik(configuration, [task], dt, "daqp", limits=[limit])
                configuration.integrate_inplace(velocity, dt)
                gap_next = mujoco.mj_geomDistance(
                    model, configuration.data, ball, wall, 1.0, fromto
                )
                expected = min_dist + (1.0 - gain) * (gap - min_dist)
                np.testing.assert_allclose(gap_next, expected, atol=1e-9)

    def test_constraint_sign_logic_across_distances(self):
        """Verify constraint sign logic works correctly for separated, touching, and
        penetrating geoms.

        This test ensures:
        1. G is non-zero when dist=0
        2. G remains consistent across separated/touching/penetrating states
        3. Constraint correctly distinguishes approaching vs separating velocities
        """
        xml = """
        <mujoco>
        <worldbody>
            <body name="sphere1">
                <joint type="free"/>
                <geom name="g1" type="sphere" size="0.05" pos="0 0 0"/>
            </body>
            <body name="sphere2">
                <joint type="free"/>
                <geom name="g2" type="sphere" size="0.05" pos="0 0 0"/>
            </body>
        </worldbody>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(xml)
        cfg = Configuration(model)

        limit = CollisionAvoidanceLimit(
            model=model,
            geom_pairs=[(["g1"], ["g2"])],
            minimum_distance_from_collisions=0.01,
            collision_detection_distance=0.2,
        )

        # Case 1: Separated geoms (dist > 0).
        qpos_separated = np.zeros(model.nq)
        qpos_separated[7:10] = [0.15, 0, 0]  # sphere2 at x=0.15, dist ≈ 0.05m
        cfg.update(qpos_separated)
        G_sep, h_sep = limit.compute_qp_inequalities(cfg, dt=0.01)
        assert G_sep is not None and h_sep is not None

        # Case 2: Touching geoms (dist ≈ 0).
        qpos_touching = np.zeros(model.nq)
        qpos_touching[7:10] = [0.1, 0, 0]  # sphere2 at x=0.1, dist ≈ 0
        cfg.update(qpos_touching)
        G_touch, h_touch = limit.compute_qp_inequalities(cfg, dt=0.01)
        assert G_touch is not None and h_touch is not None

        # Case 3: Penetrating geoms (dist < 0)/
        qpos_penetrating = np.zeros(model.nq)
        qpos_penetrating[7:10] = [0.05, 0, 0]  # sphere2 at x=0.05, dist < 0
        cfg.update(qpos_penetrating)
        G_pen, h_pen = limit.compute_qp_inequalities(cfg, dt=0.01)
        assert G_pen is not None and h_pen is not None

        # Test 1: G should be non-zero in all cases.
        self.assertTrue(np.any(G_sep[0] != 0), "G should be non-zero when separated")
        self.assertTrue(np.any(G_touch[0] != 0), "G should be non-zero when touching")
        self.assertTrue(np.any(G_pen[0] != 0), "G should be non-zero when penetrating")

        # Test 2: G should be identical across all distance states.
        # (sign correction compensates for normal flip).
        np.testing.assert_allclose(G_sep, G_touch, atol=1e-10, rtol=0)
        np.testing.assert_allclose(G_sep, G_pen, atol=1e-10, rtol=0)

        # Test 3: Verify constraint behavior for approaching vs separating velocities.
        # Create approaching velocity (sphere2 moves toward sphere1 in -x direction).
        qd_approaching = np.zeros(model.nv)
        qd_approaching[6] = -1.0  # -x velocity for sphere2

        # Create separating velocity (sphere2 moves away from sphere1 in +x direction).
        qd_separating = np.zeros(model.nv)
        qd_separating[6] = 1.0  # +x velocity for sphere2

        # Constraint is G @ qd <= h.
        # For approaching: G @ qd should be positive (constraint active).
        # For separating: G @ qd should be negative (constraint inactive).
        g_dot_qd_approaching = G_sep[0] @ qd_approaching
        g_dot_qd_separating = G_sep[0] @ qd_separating

        self.assertGreater(
            g_dot_qd_approaching,
            0,
            "G @ qd should be positive for approaching velocity",
        )
        self.assertLess(
            g_dot_qd_separating, 0, "G @ qd should be negative for separating velocity"
        )

        # Test 4: Verify constraint is satisfied for separating but may be active for
        # approaching.
        self.assertLess(
            g_dot_qd_separating,
            h_sep[0],
            "Separating velocity should satisfy constraint",
        )
        # Approaching may or may not satisfy depending on h, but should be measurable.
        self.assertIsNotNone(g_dot_qd_approaching)

    def test_touching_geoms_keep_their_contact_normal(self):
        """The segment between touching geoms has no usable direction, but the
        constraint must still act along the contact normal."""
        xml = """
        <mujoco>
          <worldbody>
            <geom name="plane" type="plane" size="1 1 .1"/>
            <geom name="table" type="box" size="1 1 .1" pos="0 0 -.1"/>
            <body pos=".3 -.2 0">
              <freejoint/>
              <geom name="object" type="{type}" size=".05 .05 .05"/>
            </body>
          </worldbody>
        </mujoco>
        """
        heights = {"sphere": 0.05, "box": 0.05, "cylinder": 0.05, "ellipsoid": 0.05}
        heights["capsule"] = 0.1
        for geom_type, height in heights.items():
            model = mujoco.MjModel.from_xml_string(xml.format(type=geom_type))
            configuration = Configuration(model)
            q = configuration.q
            for support in ("plane", "table"):
                limit = CollisionAvoidanceLimit(model, [([support], ["object"])])
                for gap in (0.0, 1e-7, -1e-7):
                    with self.subTest(object=geom_type, support=support, gap=gap):
                        q[2] = height + gap
                        configuration.update(q)
                        geom_xpos = configuration.data.geom_xpos.copy()
                        G, h = limit.compute_qp_inequalities(configuration, 1e-3)
                        assert G is not None and h is not None
                        # Moving down is blocked, sliding sideways is not.
                        np.testing.assert_allclose(G[0, :3], [0, 0, -1], atol=1e-3)
                        np.testing.assert_allclose(h, 0.0)
                        np.testing.assert_array_equal(
                            configuration.data.geom_xpos, geom_xpos
                        )

    def test_geom_touching_a_height_field_keeps_its_contact_normal(self):
        xml = """
        <mujoco>
          <asset>
            <hfield name="terrain" nrow="41" ncol="41" size="1 1 .1 .1"/>
          </asset>
          <worldbody>
            <geom name="terrain" type="hfield" hfield="terrain"/>
            <body pos=".31 -.22 .05">
              <freejoint/>
              <geom name="foot" type="sphere" size=".05"/>
            </body>
          </worldbody>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(xml)
        configuration = Configuration(model)
        limit = CollisionAvoidanceLimit(model, [(["terrain"], ["foot"])])
        q = configuration.q
        for gap in (0.0, 5e-6):
            with self.subTest(gap=gap):
                q[2] = 0.05 + gap
                configuration.update(q)
                G, _ = limit.compute_qp_inequalities(configuration, 1e-3)
                assert G is not None
                np.testing.assert_allclose(G[0, :3], [0, 0, -1], atol=1e-3)

    def test_geoms_that_closed_the_whole_gap_do_not_pass_through(self):
        xml = """
        <mujoco>
          <worldbody>
            <geom name="floor" type="plane" size="1 1 .1"/>
            <body name="tool" pos="0 0 .1">
              <joint type="slide" axis="1 0 0"/>
              <joint type="slide" axis="0 0 1"/>
              <geom name="tool" type="box" size=".05 .05 .05"/>
            </body>
          </worldbody>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(xml)
        configuration = Configuration(model)
        # Each step closes a fraction of the gap, until it is exactly zero.
        limit = CollisionAvoidanceLimit(
            model,
            [(["tool"], ["floor"])],
            minimum_distance_from_collisions=0.0,
            collision_detection_distance=0.1,
        )
        task = FrameTask("tool", "body", position_cost=1.0, orientation_cost=0.0)
        task.set_target(SE3.from_translation(np.array([-0.2, 0.0, -0.1])))
        for _ in range(30):
            velocity = solve_ik(configuration, [task], 1.0, "daqp", limits=[limit])
            configuration.integrate_inplace(velocity, 1.0)
        # The tool slides along the floor to the target's x without entering it.
        position = configuration.get_transform_frame_to_world("tool", "body")
        np.testing.assert_allclose(position.translation(), [-0.2, 0.0, 0.05], atol=1e-9)

    def test_broadphase_matches_unfiltered(self):
        """Broadphase culling yields the same (G, h) as the unfiltered scan."""
        xml_str = """
        <mujoco>
          <worldbody>
            <body><joint type="slide" axis="1 0 0"/>
              <geom name="s0" type="sphere" size=".1" pos="0 0 0"/></body>
            <body><joint type="slide" axis="1 0 0"/>
              <geom name="s1" type="sphere" size=".1" pos="0 .3 0"/></body>
            <body><joint type="slide" axis="1 0 0"/>
              <geom name="s2" type="sphere" size=".1" pos="0 .6 0"/></body>
            <body><joint type="slide" axis="1 0 0"/>
              <geom name="s3" type="sphere" size=".1" pos="0 .9 0"/></body>
          </worldbody>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(xml_str)
        configuration = Configuration(model)
        geoms = ["s0", "s1", "s2", "s3"]
        limit = CollisionAvoidanceLimit(
            model=model,
            geom_pairs=[(geoms, geoms)],
            collision_detection_distance=0.2,
        )
        # Force the broadphase path regardless of the (small) pair count.
        limit.broadphase_min_pairs = 0

        rng = np.random.RandomState(0)
        culled_at_least_once = False
        for _ in range(50):
            configuration.update(rng.uniform(-1.0, 1.0, size=model.nq))

            limit.broadphase = False
            ref = limit.compute_qp_inequalities(configuration, dt=1e-2)
            limit.broadphase = True
            opt = limit.compute_qp_inequalities(configuration, dt=1e-2)

            # array_equal treats inf == inf as equal, which is what we want for h.
            np.testing.assert_array_equal(ref.G, opt.G)
            np.testing.assert_array_equal(ref.h, opt.h)

            survivors = limit._broadphase_survivors(configuration.data)
            culled_at_least_once |= survivors.size < limit.max_num_contacts

        # Ensure the test actually exercised the culling branch (not vacuously equal).
        self.assertTrue(culled_at_least_once)

    def test_broadphase_box_stage_matches_unfiltered(self):
        """Elongated geoms that pass the sphere test but whose bounding boxes are out
        of range are culled, and (G, h) still match the unfiltered scan."""
        xml_str = """
        <mujoco>
          <asset>
            <mesh name="wedge" vertex="0 0 0  .4 0 0  0 .05 0  0 0 .08  .4 .05 .02"/>
            <hfield name="bumps" nrow="3" ncol="3" size=".2 .2 .05 .02"
                    elevation="0 .5 0  .5 1 .5  0 .5 0"/>
          </asset>
          <worldbody>
            <body><freejoint/><geom type="capsule" size=".01 .3"/></body>
            <body><freejoint/><geom type="capsule" size=".02 .2" euler="0 1 0"/></body>
            <body><freejoint/><geom type="box" size=".3 .02 .01" pos=".1 0 0"/></body>
            <body><freejoint/><geom type="ellipsoid" size=".03 .25 .02"/></body>
            <body><freejoint/><geom type="mesh" mesh="wedge"/></body>
            <body><freejoint/><geom type="cylinder" size=".02 .25"/></body>
            <body><freejoint/><geom type="hfield" hfield="bumps"/></body>
          </worldbody>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(xml_str)
        configuration = Configuration(model)
        geoms = list(range(model.ngeom))
        limit = CollisionAvoidanceLimit(
            model=model,
            geom_pairs=[(geoms, geoms)],
            collision_detection_distance=0.05,
        )
        limit.broadphase_min_pairs = 0

        rng = np.random.RandomState(0)
        box_culled = False
        for _ in range(200):
            q = np.zeros((model.nbody - 1, 7))
            q[:, :3] = rng.uniform(-0.3, 0.3, size=(model.nbody - 1, 3))
            q[:, 3:] = rng.normal(size=(model.nbody - 1, 4))
            q[:, 3:] /= np.linalg.norm(q[:, 3:], axis=1, keepdims=True)
            configuration.update(q.ravel())

            limit.broadphase = False
            ref = limit.compute_qp_inequalities(configuration, dt=1e-2)
            limit.broadphase = True
            opt = limit.compute_qp_inequalities(configuration, dt=1e-2)

            np.testing.assert_array_equal(ref.G, opt.G)
            np.testing.assert_array_equal(ref.h, opt.h)

            # Compare against the sphere test alone, with the box stage keeping all.
            survivors = limit._broadphase_survivors(configuration.data)
            with mock.patch.object(limit, "_boxes_within", _keep_all_boxes):
                sphere_kept = limit._broadphase_survivors(configuration.data)
            box_culled |= survivors.size < sphere_kept.size

        self.assertTrue(box_culled)

    def test_broadphase_box_stage_keeps_pair_near_offset_mesh(self):
        """The box stage accounts for a mesh whose geom_aabb is off-center: a
        sphere within range of the far end of an L-shaped mesh is not culled."""
        L = np.array([[0, 0, 0], [0.4, 0, 0], [0.4, 0.05, 0]])
        L = np.vstack([L, [[0.05, 0.05, 0], [0.05, 0.4, 0], [0, 0.4, 0]]])
        L = np.vstack([L, L + [0, 0, 0.05]])
        xml_str = f"""
        <mujoco>
          <asset><mesh name="L" vertex="{" ".join(map(str, L.ravel()))}"/></asset>
          <worldbody>
            <body><freejoint/><geom type="mesh" mesh="L"/></body>
            <body><freejoint/><geom type="sphere" size=".01"/></body>
          </worldbody>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(xml_str)
        self.assertGreater(np.abs(model.geom_aabb[0, :3]).max(), 0.04)

        # Align the mesh geom frame with the world, then put the sphere 0.04 above
        # the vertex farthest along +y: 0.03 from the mesh surface.
        q = np.zeros(model.nq)
        mujoco.mju_negQuat(q[3:7], model.geom_quat[0])
        q[10] = 1.0
        configuration = Configuration(model, q)
        data = configuration.data
        mesh = model.geom_dataid[0]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        vertices = model.mesh_vert[start : start + count] + data.geom_xpos[0]
        q[7:10] = vertices[np.argmax(vertices[:, 1])] + [0.0, 0.04, 0.0]
        configuration.update(q)

        limit = CollisionAvoidanceLimit(
            model=model,
            geom_pairs=[([0], [1])],
            minimum_distance_from_collisions=0.0,
            collision_detection_distance=0.05,
        )
        limit.broadphase_min_pairs = 0
        limit.broadphase = False
        ref = limit.compute_qp_inequalities(configuration, dt=1e-2)
        limit.broadphase = True
        opt = limit.compute_qp_inequalities(configuration, dt=1e-2)

        assert ref.h is not None
        self.assertTrue(np.isfinite(ref.h).all())
        np.testing.assert_array_equal(ref.G, opt.G)
        np.testing.assert_array_equal(ref.h, opt.h)

    def test_broadphase_plane_pair_matches_unfiltered(self):
        """Broadphase plane-geom culling yields the same (G, h) as the scan."""
        xml_str = """
        <mujoco>
          <worldbody>
            <geom name="floor" type="plane" size="5 5 .1"/>
            <body>
              <joint type="slide" axis="0 0 1"/>
              <geom name="link" type="sphere" size=".05"/>
              <body>
                <joint type="slide" axis="0 0 1"/>
                <geom name="s" type="sphere" size=".1"/>
              </body>
            </body>
          </worldbody>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(xml_str)
        configuration = Configuration(model)
        limit = CollisionAvoidanceLimit(
            model=model,
            geom_pairs=[(["s"], ["floor"])],
            collision_detection_distance=0.2,
        )
        limit.broadphase_min_pairs = 0
        # Sanity check: the surviving pair is in the plane-geom broadphase group.
        self.assertEqual(limit._pg_idx.size, 1)

        rng = np.random.RandomState(0)
        culled_at_least_once = False
        for _ in range(50):
            configuration.update(rng.uniform(-0.5, 1.0, size=model.nq))

            limit.broadphase = False
            ref = limit.compute_qp_inequalities(configuration, dt=1e-2)
            limit.broadphase = True
            opt = limit.compute_qp_inequalities(configuration, dt=1e-2)

            np.testing.assert_array_equal(ref.G, opt.G)
            np.testing.assert_array_equal(ref.h, opt.h)

            survivors = limit._broadphase_survivors(configuration.data)
            culled_at_least_once |= survivors.size < limit.max_num_contacts

        self.assertTrue(culled_at_least_once)


if __name__ == "__main__":
    absltest.main()
