import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from eno_calibration import checkerboard


def test_native_corner_refinement_uses_image_and_keeps_grid_order():
    gray = np.full((600, 800), 255, np.uint8)
    for row in range(9):
        for col in range(12):
            if (row+col) % 2 == 0:
                gray[30+row*60:90+row*60, 40+col*60:100+col*60] = 0
    points, _ = checkerboard.detect(gray)
    K = np.array([[650., 0., 399.5], [0., 650., 299.5], [0., 0., 1.]])
    intrinsics = dict(model='mei', width=800, height=600, K=K, D=np.zeros(4), xi=0.)
    refined = checkerboard.native_corners(gray, points[::-1]+1.4, K, intrinsics)
    assert refined is not None
    np.testing.assert_allclose(refined, points[::-1], atol=.35)
    assert checkerboard.native_corners(np.full_like(gray, 255), points, K, intrinsics) is None


def test_stereo_recovers_free_baseline_on_held_out_images():
    from eno_calibration.stereo import fit_stereo_pair

    K = np.array([[816., 0., 815.5], [0., 816., 631.5], [0., 0., 1.]])
    R = Rotation.from_rotvec([.002, .004, -.009]).as_matrix()
    t = np.array([.0637, .0015, -.0005])
    obj = checkerboard.object_points()
    frames = []
    for i in range(12):
        board_rotation = Rotation.from_rotvec([np.pi-(i-5)*.034, .02*i, -.012*i])
        left = board_rotation.apply(obj) + [.06*(i-5), .05*(i%3), 1.2+.08*i]
        right = (left-t) @ R
        cameras = {}
        for name, xyz in {'left': left, 'right': right}.items():
            pixels = xyz[:, :2] / xyz[:, 2:] * K.diagonal()[:2] + K[:2, 2]
            cameras[name] = dict(accepted=True, object_points=obj.tolist(), pixels=pixels.tolist())
        frames.append(dict(id=str(i), split='train' if i%3 else 'validation', cameras=cameras))

    result = fit_stereo_pair(frames, ('left', 'right'), K)
    np.testing.assert_allclose(result['left_from_right'], np.block([[R, t[:,None]], [np.zeros((1,3)), np.ones((1,1))]]), atol=1e-6)
    assert abs(result['baseline_mm']-np.linalg.norm(t)*1000) < .001
    assert result['validation']['rms_px'] < .001
    assert result['validation']['pairs'] == 4
