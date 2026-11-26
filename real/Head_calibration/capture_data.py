"""Frame selection and arm-only feedback pairing for fixed-head calibration."""

from real.common.capture_feedback import (
    RobotHistory as RobotHistory, relative_gripper_transform,
    MAX_FEEDBACK_GAP_NS as MAX_FEEDBACK_GAP_NS,
)

CAMERA_IDS = ("head_forward_left", "head_forward_right")
CAPTURE_DELAY_NS = 1_000_000_000
MAX_FRAME_DELAY_NS = 100_000_000
MAX_PAIR_SKEW_NS = 20_000_000


def select_pair(frames, target_ns, stable_end_ns):
    """First exposure at/after stable start + 1 s, independently for each eye."""
    selected = {}
    for camera in CAMERA_IDS:
        candidates = [
            f
            for f in frames[camera]
            if target_ns
            <= f["exposure_monotonic_ns_estimate"]
            <= min(stable_end_ns, target_ns + MAX_FRAME_DELAY_NS)
        ]
        if not candidates:
            raise RuntimeError(
                f"{camera}: no exposure within the stable capture window"
            )
        selected[camera] = min(
            candidates, key=lambda f: f["exposure_monotonic_ns_estimate"]
        )
    times = [f["exposure_monotonic_ns_estimate"] for f in selected.values()]
    if max(times) - min(times) > MAX_PAIR_SKEW_NS:
        raise RuntimeError("Head-camera pair exceeds the 20 ms exposure skew limit")
    return selected


def torso_wrist_transform(kinematics, q):
    """T_body_face_r_wrist; waist values cancel and no waist feedback is read."""
    return relative_gripper_transform(kinematics, q, "r_wrist")
