# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Fixed

- `SO3.normalize` and `SE3.normalize` accept float32 and integer parameters.
- `SO3.clamp` and `SE3.clamp` accept roll and yaw limits that extend past `±pi`. A target inside limits such as `(pi - 0.2, pi + 0.2)` could be moved to the opposite limit, as in `arm_hand_xarm_leap.py`, whose gripper starts at a roll of pi. An angle outside finite roll or yaw limits is now clipped to the nearest limit on the circle, which can be the other limit than before.
- `SupportPolygonLimit.from_vertices` merges vertices that differ only by rounding, which could cut off part of the polygon, and rejects nearly collinear points.
- `SE3.from_mocap_id` and `SE3.from_mocap_name` normalize the mocap quaternion, as MuJoCo does.

## [1.5.0] - 2026-12-20

### Added

- `SupportPolygonLimit`: a static stability limit that keeps the center of mass at least a margin inside a convex support polygon given in a body, geom or site frame's xy plane. By default a violated edge asks the center of mass back inside; `clamp_violated=True` only forbids it from getting worse, so the QP stays feasible.
- `humanoid_h2_bookshelf.py`: a Unitree H2 with Sharpa Wave hands braces on a shelf, looks at a book and reaches for it, with a floating base, planted feet and a center-of-mass task.
- `arm_aloha_pour.py`: an ALOHA pours from a bottle into a cup, with the bottle placed by a `RelativeFrameTask` relative to the cup's gripper.

### Changed

- Docs: a new banner, made from four gallery images.
- Tests pass with daqp 0.10.2 and later. `test_penalized_qp_is_robust_to_extreme_penalties` solves its small-penalty reference QP to a tight proximal tolerance, and `test_no_solution_found_throws` uses an infeasible QP instead of one that only older daqp failed to solve.
- README: new gallery of staged mink solutions, a rewritten introduction and quickstart, and a corrected feature list. Floating-base limits now point to `FreeJointVelocityLimit`, and broken example links are fixed. The gallery reflows on narrow screens instead of shrinking, and each image carries its own caption.
- `CollisionAvoidanceLimit` broadphase: pairs that pass the bounding-sphere test are now also culled by their world-aligned bounding boxes (from `geom_aabb`) before the narrow-phase `mj_geomDistance`. Spheres are loose around elongated links: on the ALOHA benchmark (1104 pairs) a median of 182 pairs per step reached the narrow phase with none in range, versus 6 now. The constraint is unchanged; the median step is ~1.3x faster on that scene.

### Fixed

- `ConfigurationLimit` now raises `LimitDefinitionError` when `min_distance_from_limits` leaves an empty range for a hinge or slide joint, as it already did for ball joints. Before, the limit was accepted and `solve_ik` later failed with `NoSolutionFound`.
- `SO3.as_rpy_radians`, `compute_*_radians`, and `SO3.clamp` / `SE3.clamp` now preserve vertical rotations at and near the `±pi/2` pitch poles (#202).
- `CollisionAvoidanceLimit` now honors `<flag filterparent="disable"/>`. As in MuJoCo, it then keeps geom pairs between parent and child bodies instead of filtering them out (#210).
- `DofFreezingTask` accepts NumPy index arrays. `np.array([0])` was rejected as empty, and longer arrays raised NumPy's ambiguous truth value error.
- `FrameTask.set_position_cost` and `set_orientation_cost` (and the `RelativeFrameTask` setters) now update the `position_cost` and `orientation_cost` attributes, which kept their constructor values. A negative orientation cost is now reported as such, not as a position cost.
- `EqualityConstraintTask` raises `TaskDefinitionError` naming the constraint for equality types other than connect, weld, joint and tendon (the flex types), instead of a bare `KeyError`.
- `UnsupportedFrame` messages have a space between their two sentences.

## [1.4.0] - 2026-10-31

### Added

- `Elastic` constraints: `constraints=[mink.Elastic(task, penalty)]` enforces `task` through an exact L1 penalty. It holds exactly like a hard constraint while it can, and yields instead of making the QP infeasible.

### Changed

- **Breaking**: Dropped Python 3.10, which reached end-of-life in October 2026. mink now requires Python 3.11 or newer.
- **Breaking**: `RelativeFrameTask.compute_error` and `compute_jacobian` now follow the `FrameTask` sign convention. IK solutions are unchanged, and a world-rooted relative task now matches `FrameTask` exactly.
- `FrameTask` and `RelativeFrameTask` now use fused native error/Jacobian kernels, with expanded derivation and convention documentation. Task QP assembly is ~1.5x faster (~1.15x end-to-end on the G1 benchmark).
- SE(3) Jacobian small-angle series now use Horner form, matching SO(3).
- **Breaking**: `CollisionAvoidanceLimit` raises `LimitDefinitionError` when `collision_detection_distance` does not exceed `minimum_distance_from_collisions`. Such a limit activated only once the minimum distance was already violated, so it could not enforce it.
- **Breaking**: `CollisionAvoidanceLimit` raises `LimitDefinitionError` when `gain` is outside (0, 1], matching `ConfigurationLimit`.
- `CollisionAvoidanceLimit` default `collision_detection_distance` raised from 0.01 to 0.05. The old 5 mm band above the default minimum distance was narrower than a single step at moderate rates, letting geoms pass through undetected (UR5e at 50 Hz penetrated 18 mm).
- `solve_ik` and `build_ik` with `limits=None` now reuse a `ConfigurationLimit` cached on the `Configuration` instead of rebuilding it every call (~2x faster on UR5e, ~5.6x on G1).
- Locked MuJoCo upgraded from 3.11.0 to 3.17.0, and Pillow, GitPython, certifi, fsspec, and urllib3 bumped to patched versions to resolve Dependabot security alerts.
- `Task.compute_qp_objective` is now derived from `compute_qp_residual`, so the two cannot disagree, and the redundant overrides in `FrameTask`, `RelativeFrameTask`, `LookAtTask`, and `AxisAlignTask` are removed. Documented that `solve_ik` builds the objective from `compute_qp_residual` when a task provides one: a subclass that overrides only `compute_qp_objective` must also override `compute_qp_residual`, either to return a matching residual or to return `None`. Reported in #188.

### Fixed

- `SO3.identity()` and `SE3.identity()` no longer share a parameter buffer, so mutating one cannot corrupt later identities.
- `FreeJointVelocityLimit` no longer freezes the caller's velocity arrays or aliases them.
- `PostureTask` now uses the correct Jacobian for ball joints, `Jr^-1(log(R*^T R))`, instead of the identity. This changes the solution only when ball-joint residual axes have unequal costs or compete with other tasks.
- `Configuration.update` now computes tendon kinematics. Previously, `mjEQ_TENDON` equality constraints in `EqualityConstraintTask` had zero error and Jacobian, and `get_inertia_matrix` dropped tendon armature.
- Corrected Lie-group exponential, logarithm, and Jacobian calculations at small rotation angles and exactly 180°. Pose tasks now retain translation–rotation coupling when the orientation residual is zero or tiny.
- `Objective.value` now includes the documented `1/2` factor on its quadratic term.
- `CollisionAvoidanceLimit` no longer drops pairs between world geoms (floors, walls, tables) and top-level bodies such as a floating base. As in MuJoCo, the world body is now exempt from the parent-child filter.
- **Breaking**: `CollisionAvoidanceLimit` bounded the per-step displacement by a velocity, `gain * (d - d_min) / dt`, loosening the limit by a factor of `1/dt` and letting geoms penetrate in a single step. The bound is now `gain * (d - d_min)`, independent of `dt`. Approach near obstacles is slower at typical timesteps; retune `gain` if needed.

## [1.3.0] - 2026-08-17

### Changed

- Documented DOF freezing: new tutorial section with video, a derivation of the reduced-QP equivalence, and docstring fixes. The docstring's joint-name recipe now covers ball and free joints, and the examples demonstrate the constraint.

- Bumped minimum `mujoco` to 3.10.0 and switched `Configuration.get_inertia_matrix` to the new `mj_fullM(model, data, dst)` signature, replacing the `mju_sym2dense` workaround (#149). Type stubs regenerated against 3.11.0.
- `move_mocap_to_frame` raises `InvalidFrame` for unknown frames instead of silently using the last frame in the model, and `CollisionAvoidanceLimit` validates geom names and ids, raising `InvalidFrame` instead of a raw `KeyError`/`IndexError`.

### Fixed

- `EqualityConstraintTask`: costs are now looked up by position in the selected subset instead of by equality id. Previously `equalities=[0, 3]` raised `IndexError` on the first solve and out-of-order subsets mapped costs to the wrong constraints.
- `ConfigurationLimit` / `Configuration.check_limits`: a limited ball joint is now constrained on its total rotation angle (`range[1]`), matching MuJoCo semantics. Previously its quaternion qpos was box-constrained against the range and `check_limits` compared the quaternion w component, so violations went undetected. See `examples/googly_eyes.py` for a demo.

| With `ConfigurationLimit` | Without |
| :---: | :---: |
| ![](https://github.com/kevinzakka/mink/blob/assets/googly_eyes.gif?raw=true) | ![](https://github.com/kevinzakka/mink/blob/assets/googly_eyes_no_limit.gif?raw=true) |

### Added

- Frame-based APIs (`FrameTask`, `RelativeFrameTask`, `LookAtTask`, `AxisAlignTask`, `Configuration` getters, `move_mocap_to_frame`) now accept an integer frame id wherever a frame name was expected, for frames without names (#166).

- Add support for Python 3.14.

- `FreeJointVelocityLimit`: bounds the linear and angular velocity of a free joint (floating base), which `VelocityLimit` ignores.

- `LookAtTask`: points a frame's local axis at a target position in the world. It is a two-DOF task that constrains only the line of sight and leaves roll about the gaze axis free, so unlike a `FrameTask` orientation target it does not over-constrain the orientation. Its Jacobian is derived in the local frame from the body Jacobian and includes the translation term, so the solver may translate the frame as well as rotate it to keep the target in view.

| UR5e wrist camera | Apollo whole-body gaze |
| :---: | :---: |
| ![](https://github.com/kevinzakka/mink/blob/assets/arm_ur5e_wrist_cam_lookat.gif?raw=true) | ![](https://github.com/kevinzakka/mink/blob/assets/humanoid_apollo.gif?raw=true) |

- `AxisAlignTask`: aligns a frame's local axis with a target *direction* in the world (a surface normal, gravity, a machine axis). It is the sibling of `LookAtTask`: look-at points an axis at a point, axis-align points it along a direction at infinity. Like look-at it is a two-DOF task that leaves roll about the axis free, but its Jacobian has no translation term since only rotation changes a direction. See `examples/arm_panda_engrave.py`, where a Panda holds the spindle normal to a curved surface while engraving.

| Panda engraving the MuJoCo "M" |
| :---: |
| ![](https://github.com/kevinzakka/mink/blob/assets/arm_panda_engrave.gif?raw=true) |

### Removed

- `examples/humanoid_h1.py` and the `unitree_h1` model assets, whose whole-body tracking is already covered by `examples/humanoid_g1.py`.

## [1.2.0] - 2026-06-20

### Changed

- `CollisionAvoidanceLimit`: added a bounding-sphere/plane broadphase that skips geom pairs out of `collision_detection_distance` range before the narrow-phase `mj_geomDistance` query, mirroring MuJoCo's `mj_filterSphere`. The assembled constraint is unchanged. ~2.9x faster collision phase, ~3.3x faster end-to-end IK on the ALOHA dual-arm scene (M1 Max). Disable with `broadphase=False`.
- `solve_ik` / `build_ik`: fused the QP objective assembly. Tasks now expose a weighted least-squares residual (`Task.compute_qp_residual`) that the solver stacks into a single `WᵀW` matmul instead of summing per-task Hessians, and `Configuration` caches resolved frame ids. ~1.3x faster end-to-end IK on the G1 humanoid (8 tasks), scaling with task count (~1.4x on a 21-task hand, M1 Max). The assembled objective is unchanged up to floating-point summation order.

## [1.1.1] - 2026-05-15

### Added

- `get_subtree_joint_ids` utility for retrieving all joints in the subtree rooted at a given body. Contribution from @maxstrobel.
- `get_body_joint_ids` utility for retrieving immediate joints belonging to a given body. Contribution from @maxstrobel.

### Changed

- `get_subtree_geom_ids` and `get_subtree_joint_ids` now reuse `get_subtree_body_ids` instead of duplicating the traversal logic. Contribution from @maxstrobel.
- Bumped minimum `mujoco` to `3.8.1` and migrated `Configuration.get_inertia_matrix` off the soon-to-break `mj_fullM` to `mju_sym2dense` on the CSR-format `data.M`.

### Fixed

- `compute_look_at_rotation` in `examples/humanoid_apollo.py` no longer divides by zero when the look target coincides with the source, which previously produced NaNs in the IK solver (#135).

## [1.1.0] - 2026-02-19

No public API changes — this is a drop-in upgrade.

### Added

- Native C extension (`_lie_ops_c`) for SE3 operations in the IK hot path, with automatic fallback to pure Python.
  - 8 fused operations (`se3_log`, `se3_rminus`, `se3_inverse_multiply`, `se3_jlog`, `se3_adjoint`, etc.) on raw double arrays, no intermediate Python objects.
  - `FrameTask`, `RelativeFrameTask`, and `Configuration` pass raw `ndarray[7]` internally for end-to-end native path.
  - Disable with `MINK_DISABLE_NATIVE=1`.
- Build backend switched to `scikit-build-core`. C extension is optional for source installs without a compiler.

### Changed

- `CollisionAvoidanceLimit`: pre-allocated scratch buffers, inlined hot loop, removed per-pair `Contact` dataclass. ~12x faster.
- `Configuration.check_limits`: vectorized using precomputed joint indices and numpy ops.

## 1.0.0 - 2025-12-19

### Changed

- Switch to `uv`.
- Deprecate Python 3.8 and 3.9.

### Added

- Associate loggers with the name "mink".
- Improve test coverage.
- Add more tests to `test_configuration_limit.py` and `test_velocity_limit.py`.
- Add support for equality constraints in `solve_ik` and `build_ik` via the `constraints` parameter.
- Add `DofFreezingTask` to freeze specific degrees of freedom using equality constraints.

## [0.0.13] - 2025-09-12

### Bugfix

* Objects already in collision repel each other instead of locking together. Contribution from @mattrobotcontributor.

## [0.0.12] - 2025-08-08

### Changed

- `solve_ik` now raises a new exception, `NoSolutionFound`, when the QP solver fails to find a solution.

### Bugfix

* Fix `Configuration.get_inertia_matrix` for MuJoCo versions >= 3.3.4.

### Added

- `clamp` method for SO3 and SE3. Contribution from @adlarkin.

## [0.0.11] - 2025-05-22

### Added

- Added `KineticEnergyRegularizationTask`, which regularizes joint displacements based on kinetic energy (inertia-weighted damping).
  - New example: [examples/kinetic_energy_reg.py](examples/kinetic_energy_reg.py).
- Add `Configuration.get_inertia_matrix()`: returns the joint-space inertia matrix at the current configuration.
- Add 3.8 and 3.13 to CI test matrix.
- Switch to `MjSpec` for model construction in examples and eliminate `dm_control` dependency.
- Added single and dual Franka Emika Panda robot examples featuring motion planning, and bi-manual coordination. Contribution from @Debojit-D.

![bimanual panda](https://github.com/kevinzakka/mink/blob/assets/dual_panda.gif?raw=true)

### Changed

- Merged task and limit exceptions to base exceptions file.
- Improved the documentation for certain tasks.

## [0.0.10] - 2025-04-22

### Changed

- Update so3.py log function to use arctan2 instead of arccos for better numerical stability.

## [0.0.9] - 2025-04-21

### Changed

- Switch Lie algebra implementation to use mujoco functions.
- Rewrite some Lie algebra methods to use derivations with least operations.
- Relax tolerances on test_solve_ik.py test_single_task_convergence.
- Relax numpy version requirement.

## [0.0.8] - 2025-04-21

### Added

- Added equality operators for SE3 and SO3.
- Added matrix Lie group interpolation.

### Changed

- Remove quadprog dependency and switch to `daqp` for examples.

## [0.0.7] - 2025-03-28

### Added

- Added support for Python 3.8.

## [0.0.6] - 2025-03-15

### Added

- Added `EqualityConstraintTask`, which is particularly useful for closed-chain mechanisms like 4-bar linkages or parallel robots. See [biped_cassie.py](examples/biped_cassie.py) for an implementation example. Contribution from @simeon-ned.

| Before | After |
|--------|-------|
| ![before](https://github.com/kevinzakka/mink/blob/assets/equality_before.gif?raw=true) | ![after](https://github.com/kevinzakka/mink/blob/assets/equality_after.gif?raw=true) |

- `Configuration.check_limits` now logs joint limit violations to `debug` rather than `warn` when `safety_break=False`.
- Added `utils.get_subtree_body_ids` to get all bodies belonging to the subtree starting at a given body.
  - Example usage of this function can be found in the [ALOHA example script](examples/arm_aloha.py) where it is used to selectively apply gravity compensation torques to the left and right arm bodies.
- Add G1 and Apollo humanoid example with a tabletop manipulation focus.

![g1 teleop](https://github.com/kevinzakka/mink/blob/assets/g1_teleop.gif?raw=true)

### Changed

- Improved ALOHA example script.
- Fixed a small bug in the exit criterion of the ALOHA example script.
- Updated Stretch example to work with MuJoCo >= 3.3.0.

## [0.0.5] - 2024-09-27

### Changed

- Changed `inf` to `mujoco.mjMAXVAL` for unbounded joint limits in `ConfigurationLimit`.

## [0.0.4] - 2024-09-26

### Changed

- Fixed a bug in `ConfigurationLimit` where the indices of the limited DoFs were storing the wrong values.
- Changed `print` statement in `Configuration::check_limits` to `logging.warning`.

### Added

- Examples:
    - Mobile Kinova loaded from a module-oriented MJCF description: [mobile_kinova.py](examples/mobile_kinova.py) (thanks @Zi-ang-Cao)
        - Removes the nested class naming convention in [tidybot.xml](tidybot.xml), allowing for seamless swapping of end-effectors.
    - Mobile Kinova with LEAP hand: [mobile_kinova_leap.py](examples/mobile_kinova_leap.py) (thanks @Zi-ang-Cao)
        - The example scripts also includes updated recommendations for controlling the mobile base, aiming to minimize unnecessary rotation.
    - UFactory xArm7 with LEAP hand: [xarm_leap.py](examples/arm_hand_xarm_leap.py)
    - Unitree H1: [humanoid_h1.py](examples/humanoid_h1.py)

## [0.0.3] - 2024-08-10

### Added

- Relative frame task.
- More examples:
    - Mobile manipulator: [mobile_tidybot.py](examples/mobile_tidybot.py)
    - Bimanual manipulator: [aloha.py](examples/arm_aloha.py)
    - Arm + dexterous hand: [arm_hand_iiwa_allegro.py](examples/arm_hand_iiwa_allegro.py)

### Changed

- Posture task cost can now be a scalar or a vector. Vector costs are useful for specifying different costs for different dofs.

## [0.0.2] - 2024-07-27

### Added

- [Documentation](https://kevinzakka.github.io/mink/).
- Damping task.

### Changed

- Restrict numpy version to < 2.0.0 for compatibility with `osqp` solver in `qpsolvers`.
- README touchup.

## [0.0.1] - 2024-07-25

Initial release.
