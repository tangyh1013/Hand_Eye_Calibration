"""Calibration-only front stations, copied exactly from eno-navigation-cpp.

No navigation runtime, frozen model package, DDS or MuJoCo is imported here.
Sources and hashes are recorded beside the fixed inputs in plans/.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from real.common.motion import GripperKinematics, WAIST_NAMES, digest, joints, vector
from real.common.paths import PROJECT_ROOT
from .plan import SDK_ROOT, FULL_URDF

INPUT = PROJECT_ROOT / "plans/Head_Chassis_calibration/front_joint_extrinsics"
CAMERAS = (
    "chassis_front_left",
    "chassis_front_right",
    "head_front_left",
    "head_front_right",
)
HOME = np.array([0.6, -0.7, 0.0, 0.0])
WORLD_BOARD = np.array(
    [[0, 0, -1, 2.2], [-1, 0, 0, 0.1], [0, 1, 0, 0.3], [0, 0, 0, 1.0]]
)
POINTS = np.array(
    [
        [(col - 5) * 0.06, (3.5 - row) * 0.06, 0.0]
        for row in range(8)
        for col in range(11)
    ]
)


def wrap(angle):
    return (np.asarray(angle) + np.pi) % (2 * np.pi) - np.pi


def base_pose(station):
    """World xy/yaw, same board-normal convention as the reference front plan."""
    return np.array(
        [
            2.2 - station["distance_axis_m"],
            0.1 + station["lateral_m"],
            np.deg2rad(station["yaw_offset_deg"]),
        ]
    )


def anchor_stations(rows, initial_pose):
    """Reference motion.station_targets: anchor first station to observed odometry."""
    initial = vector(initial_pose, 3, "observed initial base pose")
    first = rows[0]["station"]
    angle = initial[2] - np.deg2rad(first["yaw_offset_deg"])
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, -s], [s, c]])
    result = {}
    for row in rows:
        station = row["station"]
        offset = np.array(
            [
                first["distance_axis_m"] - station["distance_axis_m"],
                station["lateral_m"] - first["lateral_m"],
            ]
        )
        result[row["station_id"]] = np.r_[
            initial[:2] + R @ offset,
            wrap(
                initial[2]
                + np.deg2rad(station["yaw_offset_deg"] - first["yaw_offset_deg"])
            ),
        ]
    return result


def transform_xyyaw(pose):
    x, y, a = pose
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, 0], [0, 0, 0, 1.0]])


def quintic(start, target, duration, t):
    u = np.clip(t / duration, 0.0, 1.0)
    delta = np.asarray(target) - start
    return (
        np.asarray(start) + delta * (u**3 * (10 - 15 * u + 6 * u * u)),
        delta * (30 * u * u * (1 - u) ** 2 / duration),
        delta * (60 * u * (1 - u) * (1 - 2 * u) / duration**2),
    )


def joint_duration(start, target, speed=1.0):
    delta = np.max(np.abs(np.asarray(target) - start))
    return max(
        2.0, 1.875 * delta / (0.15 * speed), np.sqrt(5.774 * delta / (0.3 * speed**2))
    )


@dataclass(frozen=True)
class FrontPlan:
    rows: tuple
    nominal: dict
    hardware: dict
    source: dict
    urdf: Path
    limits: np.ndarray

    def timeline(self, speed=1.0):
        if not np.isfinite(speed) or not 0 < speed <= 1:
            raise ValueError("speed must be in (0,1]")
        result = []
        q = HOME.copy()
        base = base_pose(self.rows[0]["station"])
        elapsed = 0.0
        for row in self.rows:
            target_base = base_pose(row["station"])
            if not np.array_equal(base, target_base):
                delta = target_base - base
                delta[2] = wrap(delta[2])
                move = max(
                    2.0,
                    1.875 * np.linalg.norm(delta[:2]) / (0.08 * speed),
                    1.875 * abs(delta[2]) / (0.08 * speed),
                )
                result.append(
                    dict(
                        kind="base",
                        start_s=elapsed,
                        move_s=move,
                        hold_s=1.0,
                        start_base=base.tolist(),
                        target_base=target_base.tolist(),
                        q_rad=q.tolist(),
                    )
                )
                elapsed += move + 1.0
                base = target_base
            target = np.array(row["q_rad"])
            move = joint_duration(q, target, speed)
            result.append(
                dict(
                    kind="waist",
                    start_s=elapsed,
                    move_s=move,
                    hold_s=2.0,
                    start_q_rad=q.tolist(),
                    target_q_rad=target.tolist(),
                    base_pose=base.tolist(),
                    capture={**row, "capture_time_s": elapsed + move + 1.0},
                )
            )
            elapsed += move + 2.0
            q = target
        move = joint_duration(q, HOME, speed)
        result.append(
            dict(
                kind="waist",
                start_s=elapsed,
                move_s=move,
                hold_s=1.0,
                start_q_rad=q.tolist(),
                target_q_rad=HOME.tolist(),
                base_pose=base.tolist(),
                capture=None,
            )
        )
        return dict(
            format="sw1_front_joint_calibration_v1",
            segments=result,
            duration_s=elapsed + move + 1.0,
            camera_names=list(CAMERAS),
            joint_names=list(WAIST_NAMES),
            source=self.source,
            urdf_sha256=digest(self.urdf),
            stations=12,
            capture_count=len(self.rows),
            speed=speed,
            board=dict(
                size_m=[0.8, 0.6], square_m=0.06, world_from_board=WORLD_BOARD.tolist()
            ),
            mounting_frames=self.nominal["camera_parents"],
            kinematic_preview_only=True,
        )


def load_plan(folder=INPUT, sdk_root=SDK_ROOT):
    folder = Path(folder)
    source = json.loads((folder / "provenance.json").read_text())
    for name, record in source["files"].items():
        if digest(folder / name) != record["sha256"]:
            raise ValueError(f"Reference input changed: {name}")
    rows = json.loads((folder / "plan.json").read_text())
    nominal = json.loads((folder / "nominal.json").read_text())
    hardware = json.loads((folder / "hardware.json").read_text())
    if len(rows) != 96 or len({r["id"] for r in rows}) != 96:
        raise ValueError("Expected exact 96-pose reference plan")
    stations = {r["station_id"] for r in rows}
    if stations != set(range(12)) or any(
        sum(r["station_id"] == s for r in rows) != 8 for s in stations
    ):
        raise ValueError("Expected 12 stations with 8 poses each")
    if sum(r["split"] == "validation" for r in rows) != 24:
        raise ValueError("Reference holdout split changed")
    if tuple(nominal["camera_order"]) != CAMERAS:
        raise ValueError("Unexpected front camera roles")
    urdf = Path(sdk_root) / FULL_URDF
    model = joints(urdf)
    limits = np.array(
        [
            [float(model[n].find("limit").get(k)) for k in ("lower", "upper")]
            for n in WAIST_NAMES
        ]
    )
    for row in rows:
        q = vector(row["q_rad"], 4, "waist target")
        if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
            raise ValueError("Reference pose violates local SDK mechanical limit")
    # Use the actual local kinematic chain when fitting images generated/collected here.
    nominal = json.loads(json.dumps(nominal))
    fk = GripperKinematics(urdf)
    parent = "chassis_base"
    for record in nominal["chain"]:
        joint = model[record["name"]]
        child = joint.find("child").get("link")
        record.update(
            parent_from_body_zero=np.linalg.solve(
                fk.transform(parent, {}), fk.transform(child, {})
            ).tolist(),
            reference_qpos=0.0,
            center=[0.0, 0.0, 0.0],
            axis=[float(x) for x in joint.find("axis").get("xyz").split()],
            limits_rad=limits[list(WAIST_NAMES).index(record["name"])].tolist(),
        )
        parent = child
    # Reference simulation also widens the virtual canvas, retaining focal length.
    nominal["detector"]["rectified_size"] = [2048, 1264]
    nominal["rectified_K"] = [
        [816.0, 0.0, 1023.5],
        [0.0, 816.0, 631.5],
        [0.0, 0.0, 1.0],
    ]
    nominal["intrinsics_status"] = hardware["intrinsics_status"]
    nominal["local_urdf_sha256"] = digest(urdf)
    return FrontPlan(tuple(rows), nominal, hardware, source, urdf, limits)


def require_front_channels(hardware):
    mapping = hardware["camera_ids"]
    if set(mapping) != set(CAMERAS) or any(
        not isinstance(mapping[c], str) or not mapping[c] for c in CAMERAS
    ):
        raise ValueError(
            "Front chassis camera channels are unbound. Supply verified front-camera IDs; chassis_left/right are REAR cameras in the reference and cannot be reused."
        )
    if len(set(mapping.values())) != 4 or any(
        mapping[n] in ("chassis_left", "chassis_right") for n in CAMERAS[:2]
    ):
        raise ValueError(
            "Duplicate cameras or rear chassis channels cannot serve the front group"
        )
    return mapping
