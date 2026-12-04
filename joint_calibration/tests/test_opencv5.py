import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from eno_calibration.adapters.simulation.mei import unproject

ROOT = Path(__file__).resolve().parents[1]


def test_hardware_entry_opens_help_with_opencv_5():
    assert cv2.__version__.split('.')[0] == '5'
    launcher = ROOT.parent / 'real/Head_Chassis_calibration/run.sh'
    result = subprocess.run(
        ['bash', str(launcher), '--help'],
        cwd=ROOT.parent,
        env=dict(os.environ, SDK_PYTHON=sys.executable),
        capture_output=True,
        check=False,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert '--group {front,rear,head-front}' in result.stdout


def test_capture_worker_opens_help_with_legacy_navigation_pnp():
    script = """
import runpy
import sys

from eno_localization.sources import planar_board

# The older navigation module exposes pose_candidates and a fixed-threshold estimate_pose.
if hasattr(planar_board, 'DEFAULT_MAX_REPROJECTION_ERROR_PX'):
    del planar_board.DEFAULT_MAX_REPROJECTION_ERROR_PX

sys.argv[1:] = ['--help']
runpy.run_module('eno_calibration.adapters.sdkpy.capture_worker', run_name='__main__')
"""
    result = subprocess.run(
        [sys.executable, '-c', script],
        capture_output=True,
        check=False,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert '--start-file' in result.stdout


def test_mei_inverse_projection_recovers_pixels_at_image_edges():
    config = json.loads((ROOT / 'assets/simulation/front/render_config.json').read_text())
    k = config['cameras']['chassis_left']['intrinsics']
    pixels = np.array([[0., 0.], [1631., 0.], [0., 1263.], [1631., 1263.], [812., 631.]])
    rays, valid = unproject(pixels, k)
    assert valid.all()
    np.testing.assert_allclose(np.linalg.norm(rays, axis=1), 1., atol=1e-12, rtol=0.)

    plane = rays[:, :2] / (rays[:, 2:] + k['xi'])
    camera_matrix = np.array([[k['fx'], 0., k['cx']], [0., k['fy'], k['cy']], [0., 0., 1.]])
    distortion = np.array([k[key] for key in ('k1', 'k2', 'p1', 'p2')])
    projected, _ = cv2.projectPoints(
        np.column_stack((plane, np.ones(len(plane)))),
        np.zeros(3),
        np.zeros(3),
        camera_matrix,
        distortion,
    )
    np.testing.assert_allclose(projected.reshape(-1, 2), pixels, atol=1e-6, rtol=0.)
