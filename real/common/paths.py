"""Installed motion inputs are independent of disposable run outputs."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PLAN_ROOT = PROJECT_ROOT / "plans"
HEAD_EXTRINSIC_PLAN = PLAN_ROOT / "Head_calibration/head_extrinsic_right_20261126/trajectory.json"
HEAD_LEGACY_PLAN = PLAN_ROOT / "Head_calibration/head_right_motion_j6_22_replanned_20261126/trajectory.json"
WRIST_EXTRINSIC_PLAN = PLAN_ROOT / "Wrist_calibration/wrist_extrinsic_20261126/trajectory.json"
WRIST_LEGACY_PLAN = PLAN_ROOT / "Wrist_calibration/calibration_motion/trajectory.json"
