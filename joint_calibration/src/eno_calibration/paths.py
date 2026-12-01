"""Explicit ownership of calibration outputs and sibling navigation dependencies."""
import os
from pathlib import Path


def calibration_root():
    return Path(__file__).resolve().parents[2]


def project_root():
    return calibration_root().parent


def navigation_root():
    return Path(os.environ.get('ENO_NAVIGATION_ROOT',
                               project_root().parent/'eno-navigation-cpp')).expanduser().resolve()


def output_root():
    return project_root()/'output/joint_calibration'
