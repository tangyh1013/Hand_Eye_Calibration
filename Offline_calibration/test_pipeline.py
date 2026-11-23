"""Ensure withheld frames and simulator answers cannot enter the parameter fit."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from calibrate import calibrate_side, main
from dataset import Frame, board_points, detect_corners, load_simulation
from geometry import from_vector, inverse
from intrinsics import Camera


class PipelineTests(unittest.TestCase):
    def test_validation_robot_poses_do_not_change_fitted_parameters(self):
        rng = np.random.default_rng(13)
        points = board_points((11, 8), 0.06)
        K = np.array([[260.0, 0, 319.5], [0, 250.0, 239.5], [0, 0, 1.0]])
        camera = Camera("fisheye", K, np.array([0.04, -0.002, 0.0005, 0.0]), (640, 480))
        X = from_vector([0.3, -0.2, 0.1, 0.04, -0.02, 0.06])
        B = from_vector([0.1, 0, 0.2, 1.0, 0, 0.8])
        frames = []
        for i in range(34):
            C = from_vector(
                np.r_[
                    rng.uniform(-0.5, 0.5, 3),
                    rng.uniform(-0.15, 0.15, 2),
                    rng.uniform(0.7, 1.0),
                ]
            )
            frames.append(
                Frame(
                    str(i),
                    "left",
                    "fit" if i < 31 else "validation",
                    Path("unused.png"),
                    "unused",
                    B @ inverse(C) @ inverse(X),
                    "arm_link7_l",
                    camera.project(points, C),
                )
            )
        original = calibrate_side(frames, points, (640, 480), "fisheye")
        self.assertTrue(original["quality_passed"])
        changed = deepcopy(frames)
        for frame in changed[31:]:
            frame.T_base_gripper[0, 3] += 0.15
        result = calibrate_side(changed, points, (640, 480), "fisheye")
        for name in ("K", "D", "T_gripper_camera", "T_base_board"):
            np.testing.assert_allclose(result[name], original[name], atol=1e-12)
        self.assertFalse(result["quality_passed"])
        with self.assertRaisesRegex(ValueError, ">30"):
            calibrate_side(frames[:30] + frames[31:], points, (640, 480), "fisheye")

    def test_loader_needs_no_optical_truth_or_predicted_corners(self):
        capture = {
            "id": "left_001",
            "use": "fit",
            "image_path": "missing.png",
            "image_sha256": "wrong",
            "T_base_gripper_planned": np.eye(4).tolist(),
            "gripper_frame": "arm_link7_l",
        }
        source = {
            "simulation_only": True,
            "board": {"inner_corners": [11, 8], "square_size_m": 0.06},
            "segments": [{"side": "left", "capture": capture}],
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "trajectory.json"
            path.write_text(json.dumps(source))
            frames, pattern, points = load_simulation(path, root)
            self.assertEqual(len(frames), 1)
            self.assertEqual(points.shape, (88, 3))
            (root / "missing.png").write_bytes(b"changed image")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                detect_corners(frames, pattern)
            # Neither missing nor corrupt simulated answer fields affect observations.
            source["camera_assumptions"] = {"nominal_fov_hvd_deg": "invalid truth"}
            source["board"]["center_base_m"] = "invalid truth"
            capture["T_base_optical_nominal"] = "invalid truth"
            capture["predicted_corners_px"] = "invalid truth"
            path.write_text(json.dumps(source))
            again, _, _ = load_simulation(path, root)
            np.testing.assert_array_equal(
                again[0].T_base_gripper, frames[0].T_base_gripper
            )
            # A missing requested camera must not produce a vacuous PASS report.
            with self.assertRaisesRegex(ValueError, "no capture"):
                main(
                    [
                        "--plan",
                        str(path),
                        "--image-root",
                        str(root),
                        "--side",
                        "right",
                        "--output",
                        str(root / "output"),
                    ]
                )
            self.assertTrue((root / "output/failure.json").exists())
            source["segments"].append(deepcopy(source["segments"][0]))
            path.write_text(json.dumps(source))
            with self.assertRaisesRegex(ValueError, "unique"):
                load_simulation(path, root)


if __name__ == "__main__":
    unittest.main()
