"""Independent URDF FK vs moving MuJoCo scene and fixed-station camera mounts."""

import numpy as np

from real.Head_Chassis_calibration.front_plan import CAMERAS, base_pose, load_plan
from real.common.motion import GripperKinematics, WAIST_NAMES
from sim.Head_Chassis_calibration.front_scene import build, set_pose
from sim.Head_Chassis_calibration.scene import camera_pose
from Offline_calibration.head_chassis_extrinsics.geometry import parent_poses


def test_all_camera_mounts_follow_measured_four_joint_fk():
    plan = load_plan()
    _, model, data = build(plan)
    fk = GripperKinematics(plan.urdf)
    for row in plan.rows:
        set_pose(model, data, base_pose(row["station"]), row["q_rad"])
        root = data.body("chassis_base")
        world = np.eye(4)
        world[:3, :3] = root.xmat.reshape(3, 3)
        world[:3, 3] = root.xpos
        values = dict(zip(WAIST_NAMES, row["q_rad"]))
        poses = parent_poses(row["q_rad"], plan.nominal)[0]
        for i, name in enumerate(CAMERAS):
            local = np.linalg.solve(
                fk.transform("chassis_base", values),
                fk.transform(plan.nominal["camera_parents"][name], values),
            )
            np.testing.assert_allclose(local, poses[i], atol=1e-9)
            T = world @ local @ plan.nominal["cameras"][name]
            position, rotation = camera_pose(data, name)
            np.testing.assert_allclose(position, T[:3, 3], atol=1e-9)
            np.testing.assert_allclose(rotation, T[:3, :3], atol=1e-9)
        np.testing.assert_allclose(
            data.body("ground_board").xpos, [2.2, 0.1, 0.3], atol=1e-12
        )
