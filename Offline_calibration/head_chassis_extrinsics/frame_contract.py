"""Offline calibration frame contracts, not a second transform buffer or localizer."""

from copy import deepcopy
from .geometry import camera_order


def resolve(nominal):
    names = camera_order(nominal)
    expected = {
        name: (
            "chassis_base" if nominal["camera_chain_depths"][name] == 0 else "body_face"
        )
        for name in names
    }
    if nominal["camera_parents"] != expected:
        raise ValueError(
            "Calibration parent/chain mismatch; no inferred base_link/chassis_base transform"
        )
    default = dict(
        schema_version=1,
        transform_convention="parent_from_child",
        length_unit="m",
        optimization_base_frame="chassis_base",
        joint_tip_frame="body_face",
        optical_axes="x_right_y_down_z_forward",
        optical_frames={name: name + "_optical" for name in names},
        board_pose_scope="station_local_chassis_from_board",
    )
    result = deepcopy(nominal.get("frame_contract", default))
    if set(result) != set(default) or any(
        result[k] != v for k, v in default.items() if k != "optical_frames"
    ):
        raise ValueError("Unsupported calibration frame contract")
    optical = result["optical_frames"]
    if (
        not isinstance(optical, dict)
        or set(optical) != set(names)
        or any(
            not isinstance(v, str) or not v.strip() or v in expected.values()
            for v in optical.values()
        )
        or len(set(optical.values())) != len(names)
    ):
        raise ValueError("Invalid optical frame identities")
    return result


def annotate(nominal):
    nominal["frame_contract"] = resolve(nominal)
    return nominal


def station_id(frame):
    value = frame.get("station_id", frame.get("board_id"))
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("Invalid calibration station_id")
    if "board_id" in frame and frame["board_id"] != value:
        raise ValueError("Conflicting legacy board_id and station_id")
    return value


def validate_observation_domains(frames):
    domains = [f.get("source_domain") for f in frames]
    if all(d is None for d in domains):
        return "legacy_unspecified"
    if any(d is None for d in domains):
        raise ValueError("Mixed declared and missing source domains")
    first = domains[0]
    if any(d != first for d in domains):
        raise ValueError("Calibration spans changed source clock/epoch/frame")
    source_domain(**first)
    return deepcopy(first)


def source_domain(*, clock_id, odom_epoch, odom_frame, base_frame):
    if any(
        not isinstance(s, str) or not s.strip()
        for s in (clock_id, odom_frame, base_frame)
    ):
        raise ValueError("Missing odometry source frame/clock")
    if (
        isinstance(odom_epoch, bool)
        or not isinstance(odom_epoch, int)
        or odom_epoch < 0
        or odom_frame == base_frame
    ):
        raise ValueError("Invalid odometry source domain")
    return dict(
        clock_id=clock_id,
        odom_epoch=odom_epoch,
        odom_frame=odom_frame,
        base_frame=base_frame,
    )


def static_mounts(contract, cameras):
    # Only installation edges. Dynamic joint FK and localization have other owners.
    return [
        dict(
            parent=c["parent"],
            child=contract["optical_frames"][name],
            kind="static",
            parent_from_child=c["parent_from_optical"],
        )
        for name, c in cameras.items()
    ]
