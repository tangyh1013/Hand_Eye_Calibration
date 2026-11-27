"""Conservative planning envelope after the recorded right-wrist stall."""

from pathlib import Path
import math

RIGHT_J6_UPPER_RAD = math.radians(22.0)
DEFAULT_TRAJECTORY = (
    Path(__file__).resolve().parents[2]
    / "output/sim/Head_calibration/artifacts/head_right_motion_j6_22_replanned_20261126/trajectory.json"
)
SITE_CONSTRAINTS = {
    "right_j6_upper_rad": RIGHT_J6_UPPER_RAD,
    "evidence_run": "head_right_real_20261126T022732_911054Z",
    "reason": "J6 stalled near +25.37 deg toward +30.12 deg with 15.5-16.2 Nm estimated torque",
    "physical_cause_confirmed": False,
    "planning_margin_only": True,
}


def apply_site_limits(checks):
    checks.hi[5] = min(checks.hi[5], RIGHT_J6_UPPER_RAD)

