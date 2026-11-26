"""Geometry gates, collision-sampled connections and right-arm replay."""

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from sim.Head_calibration.head_camera_scene import (
    CORNER_LOCAL,
    EYES,
    JOINT_NAMES,
    OPENING_LOCAL,
    OUTLINE_LOCAL,
    FisheyeProjection,
    board_points,
    camera_pose,
)
from sim.Head_calibration.head_camera_site_limits import (
    RIGHT_J6_UPPER_RAD, SITE_CONSTRAINTS, apply_site_limits,
)

MAX_STEP = 0.035
V_MAX, A_MAX = 0.30, 0.50
MIN_SPACING = 5.0
MIN_DISTANCE, MAX_DISTANCE = 0.18, 0.85


class SceneChecks:
    def __init__(self, model, data, projection=None):
        self.model, self.data = model, data
        self.projection = projection or FisheyeProjection()
        data.qpos[:] = 0
        mujoco.mj_fwdPosition(model, data)
        self.cameras = {eye: camera_pose(data, eye) for eye in EYES}
        self.baseline = {}
        for contact in data.contact:
            key = tuple(sorted(contact.geom))
            self.baseline[key] = min(self.baseline.get(key, 0), float(contact.dist))
        self.lo, self.hi = model.jnt_range[:, 0] + 0.04, model.jnt_range[:, 1] - 0.04
        apply_site_limits(self)
        self.ray_groups = np.array([1, 1, 1, 1, 0, 1], dtype=np.uint8)
        self.samples_checked = 0
        self.rng = np.random.default_rng(20261125)

    def within_limits(self, q):
        q = np.asarray(q)
        return (
            q.shape == (7,)
            and np.isfinite(q).all()
            and np.all(q >= self.lo)
            and np.all(q <= self.hi)
        )

    def collision_free(self, q):
        if not self.within_limits(q):
            return False
        self.data.qpos[:] = q
        mujoco.mj_fwdPosition(self.model, self.data)
        self.samples_checked += 1
        for contact in self.data.contact:
            key = tuple(sorted(contact.geom))
            allowed = self.baseline[key] - 0.0005 if key in self.baseline else -1e-5
            if contact.dist < allowed:
                return False
        return True

    def path(self, origin, target, step=MAX_STEP):
        count = max(
            2, int(np.ceil(np.abs(np.asarray(target) - origin).max() / step)) + 1
        )
        return all(
            self.collision_free(origin + u * (target - origin))
            for u in np.linspace(0, 1, count)
        )

    def visible(self, origin, points):
        delta = points - origin
        lengths = np.linalg.norm(delta, axis=1)
        distances = np.zeros(len(points))
        ids = np.zeros(len(points), dtype=np.int32)
        mujoco.mj_multiRay(
            self.model,
            self.data,
            origin,
            (delta / lengths[:, None]).ravel(),
            self.ray_groups,
            True,
            -1,
            ids,
            distances,
            len(points),
            2.0,
        )
        return not np.any((distances >= 0) & (distances < lengths - 0.0003))

    def capture(self, q, full=True):
        if not self.within_limits(q):
            return None
        self.data.qpos[:] = q
        mujoco.mj_kinematics(self.model, self.data)
        body = self.data.body("right_calibration_board")
        center = body.xpos.copy()
        rotation = body.xmat.reshape(3, 3).copy()
        points = board_points(self.data, CORNER_LOCAL)
        outline = board_points(self.data, OUTLINE_LOCAL)
        opening = board_points(self.data, OPENING_LOCAL)
        metrics = {}
        for eye, (position, cam_rotation) in self.cameras.items():
            delta = position - center
            distance = np.linalg.norm(delta)
            if not MIN_DISTANCE <= distance <= MAX_DISTANCE:
                return None
            cosine = float(np.dot(-rotation[:, 2], delta / distance))
            if cosine < np.cos(np.deg2rad(60)):
                return None
            edge = self.projection.project(outline, position, cam_rotation)
            if np.any(edge < [8, 8]) or np.any(
                edge > [self.projection.width - 9, self.projection.height - 9]
            ):
                return None
            pixels = self.projection.project(points, position, cam_rotation)
            grid = pixels.reshape(8, 11, 2)
            spacing = min(
                np.linalg.norm(np.diff(grid, axis=0), axis=2).min(),
                np.linalg.norm(np.diff(grid, axis=1), axis=2).min(),
            )
            if spacing < MIN_SPACING:
                return None
            metrics[eye] = {
                "distance_m": float(distance),
                "incidence_deg": float(np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))),
                "min_corner_spacing_px": float(spacing),
                "outline": self.projection.project(opening, position, cam_rotation),
                "corners": pixels,
            }
        if full:
            if not self.collision_free(q):
                return None
            if not all(
                self.visible(position, points) for position, _ in self.cameras.values()
            ):
                return None
        return {
            "q": np.array(q).copy(),
            "position": center,
            "rotation": rotation,
            "metrics": metrics,
        }

    def connect(self, start, goal, iterations=1200):
        """RRT-Connect fallback; every returned edge is checked at MAX_STEP."""
        start, goal = np.asarray(start), np.asarray(goal)
        if not self.within_limits(start) or not self.within_limits(goal):
            return None
        if self.path(start, goal):
            return [start.copy(), goal.copy()]
        trees = [([start.copy()], [-1]), ([goal.copy()], [-1])]

        def extend(tree, target):
            nodes, parents = tree
            nearest = int(np.argmin(np.linalg.norm(np.asarray(nodes) - target, axis=1)))
            delta = target - nodes[nearest]
            length = np.linalg.norm(delta)
            if length < 1e-9:
                return nearest, True
            q = nodes[nearest] + delta * min(1, 0.28 / length)
            if not self.path(nodes[nearest], q):
                return None, False
            nodes.append(q)
            parents.append(nearest)
            return len(nodes) - 1, length <= 0.28

        def ancestry(tree, index):
            result = []
            while index != -1:
                result.append(tree[0][index])
                index = tree[1][index]
            return result[::-1]

        for iteration in range(iterations):
            a = iteration % 2
            b = 1 - a
            target = (
                trees[b][0][-1]
                if self.rng.random() < 0.15
                else self.rng.uniform(self.lo, self.hi)
            )
            ia, _ = extend(trees[a], target)
            if ia is None:
                continue
            for _ in range(60):
                ib, reached = extend(trees[b], trees[a][0][ia])
                if ib is None:
                    break
                if reached:
                    pa, pb = ancestry(trees[a], ia), ancestry(trees[b], ib)
                    path = pa + pb[-2::-1] if a == 0 else pb + pa[-2::-1]
                    return self.shortcut(path)
        return None

    def shortcut(self, path):
        path = list(path)
        for _ in range(50):
            if len(path) < 3:
                break
            a, b = sorted(self.rng.choice(len(path), 2, replace=False))
            if b > a + 1 and self.path(path[a], path[b]):
                path = path[: a + 1] + path[b:]
        return path


def move_duration(origin, target):
    delta = float(np.abs(np.asarray(target) - origin).max())
    return max(1.0, 1.875 * delta / V_MAX, np.sqrt(5.773502692 * delta / A_MAX))


class HeadMotion:
    def __init__(self, path, model):
        self.path = Path(path)
        self.plan = json.loads(self.path.read_text())
        if (
            self.plan.get("format") != "sw1_right_arm_head_calibration_v1"
            or self.plan.get("simulation_only") is not True
        ):
            raise ValueError("Expected a simulation-only right-arm head-camera plan")
        if self.plan["camera_assumptions"] != FisheyeProjection().metadata():
            raise ValueError("Plan optics differ from the current nominal head model")
        scene = self.path.parent / self.plan["scene"]
        if hashlib.sha256(scene.read_bytes()).hexdigest() != self.plan["scene_sha256"]:
            raise ValueError("Saved scene no longer matches the verified trajectory")
        if (
            self.plan["joint_names"] != JOINT_NAMES
            or [model.joint(i).name for i in range(model.njnt)] != JOINT_NAMES
        ):
            raise ValueError("Only the seven right-arm joints may be controlled")
        self.segments = self.plan["segments"]
        self.targets = np.asarray(
            [s["target_qpos"] for s in self.segments], dtype=float
        )
        self.moves = np.array([s["move_s"] for s in self.segments])
        self.holds = np.array([s["hold_s"] for s in self.segments])
        if (
            self.targets.shape != (len(self.segments), 7)
            or not np.isfinite(self.targets).all()
            or not np.isfinite(self.moves).all()
            or not np.isfinite(self.holds).all()
            or np.any(self.moves <= 0)
            or np.any(self.holds < 0)
            or np.any(self.targets < model.jnt_range[:, 0])
            or np.any(self.targets > model.jnt_range[:, 1])
        ):
            raise ValueError("Invalid trajectory positions or timings")
        if "site_constraints" in self.plan:
            if self.plan["site_constraints"] != SITE_CONSTRAINTS:
                raise ValueError("Trajectory site constraints differ from this installation")
            if np.any(self.targets[:, 5] > RIGHT_J6_UPPER_RAD):
                raise ValueError("J6 exceeds the +22 degree site planning cap")
        initial = np.asarray(self.plan["initial_qpos"], dtype=float)
        np.testing.assert_allclose(initial, np.zeros(7), atol=1e-12)
        np.testing.assert_allclose(self.targets[-1], initial, atol=1e-12)
        self.origins = np.vstack([initial, self.targets[:-1]])
        for origin, target, duration in zip(self.origins, self.targets, self.moves):
            if duration + 1e-8 < move_duration(origin, target):
                raise ValueError("Trajectory exceeds velocity/acceleration limits")
        self.ends = np.cumsum(self.moves + self.holds)
        self.starts = np.r_[0, self.ends[:-1]]
        self.duration = float(self.ends[-1])
        np.testing.assert_allclose(self.duration, self.plan["total_duration_s"])

    def sample(self, elapsed):
        elapsed = float(np.clip(elapsed, 0, self.duration))
        i = min(
            int(np.searchsorted(self.ends, elapsed, side="right")), len(self.ends) - 1
        )
        local = elapsed - self.starts[i]
        u = np.clip(local / self.moves[i], 0, 1)
        q = self.origins[i] + u**3 * (10 + u * (-15 + 6 * u)) * (
            self.targets[i] - self.origins[i]
        )
        phase = (
            "DONE"
            if elapsed >= self.duration
            else "HOLD"
            if local >= self.moves[i]
            else "MOVE"
        )
        return q, i, phase
