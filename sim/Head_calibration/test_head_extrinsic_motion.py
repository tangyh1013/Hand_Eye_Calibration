import numpy as np
from scipy.spatial.transform import Rotation

from sim.Head_calibration.head_extrinsic_motion import motion_excitation, pose_features


def poses(rotations):
    values = np.tile(np.eye(4), (len(rotations), 1, 1))
    values[:, :3, :3] = Rotation.from_rotvec(rotations).as_matrix()
    values[:, :3, 3] = np.arange(len(rotations))[:, None] * [0.02, 0.01, -0.01]
    return values


def test_translation_and_single_axis_do_not_count_as_good_excitation():
    translation = motion_excitation(poses(np.zeros((5, 3))))
    assert translation["translation_constraint_rank"] == 0
    assert not translation["multi_axis_excitation_passed"]
    single = motion_excitation(poses([[0, 0, angle] for angle in (-0.6, -0.3, 0, 0.3, 0.6)]))
    assert single["translation_constraint_rank"] == 2
    assert not single["multi_axis_excitation_passed"]


def test_nonparallel_rotations_have_translation_excitation():
    report = motion_excitation(poses([
        [0, 0, 0], [0.5, 0, 0], [-0.5, 0, 0],
        [0, 0.5, 0], [0, -0.5, 0], [0, 0, 0.5],
    ]))
    assert report["translation_constraint_rank"] == 3
    assert report["multi_axis_excitation_passed"]


def test_diversity_sees_board_roll_with_identical_normal():
    points = [
        {"position": np.zeros(3), "rotation": Rotation.from_euler("z", a).as_matrix()}
        for a in (0, 0.4)
    ]
    np.testing.assert_allclose(points[0]["rotation"][:, 2], points[1]["rotation"][:, 2])
    features = pose_features(points)
    assert np.linalg.norm(features[0] - features[1]) > 1
