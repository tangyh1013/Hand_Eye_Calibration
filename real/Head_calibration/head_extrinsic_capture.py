"""Collect head extrinsic observations; never solve calibration during motion."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from real.Head_calibration.head_camera_sim_to_real import main
from sim.Head_calibration.head_extrinsic_motion import DEFAULT_EXTRINSIC_TRAJECTORY


if __name__ == "__main__":
    main(default_plan=DEFAULT_EXTRINSIC_TRAJECTORY)
