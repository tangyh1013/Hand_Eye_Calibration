"""Cumulative coverage must exclude the other wrist and held-out images."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import unittest
from unittest.mock import patch

import numpy as np

from sim.Wrist_calibration.coverage_metrics import SHAPE, coverage_history, coverage_report


class CoverageTests(unittest.TestCase):
    def test_per_eye_union_deduplicates_pixels_and_excludes_validation(self):
        left_half = np.zeros(SHAPE, dtype=bool)
        left_half[:, :320] = True
        right_half = ~left_half
        masks = {"l1": left_half, "l2": left_half, "lv": right_half, "r1": right_half}
        plan = {
            "segments": [
                {"side": side, "capture": {"id": key, "use": use, "time_s": t}}
                for t, (side, key, use) in enumerate(
                    [
                        ("left", "l1", "fit"),
                        ("left", "l2", "fit"),
                        ("left", "lv", "validation"),
                        ("right", "r1", "fit"),
                    ]
                )
            ]
        }
        with patch(
            "sim.Wrist_calibration.coverage_metrics.read_board_mask", side_effect=lambda c: masks[c["id"]]
        ):
            report = coverage_report(plan)
            for side in ("left", "right"):
                self.assertEqual(report["sides"][side]["fit_union_fraction"], 0.5)
                self.assertFalse(report["sides"][side]["target_met"])
            self.assertEqual(report["sides"]["left"]["all_union_fraction"], 1.0)
            union, counts, history = coverage_history(plan, "left")
            self.assertEqual(len(history), 2)
            self.assertEqual(counts.max(), 2)
            np.testing.assert_array_equal(union, left_half)


if __name__ == "__main__":
    unittest.main()
