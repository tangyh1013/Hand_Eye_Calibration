"""Export named arm targets for review; this does not approve or run hardware motion."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from preview_calibration_motion import build_scene, make_plan
from view_urdf_mujoco import DEFAULT_URDF


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/real_candidate.json"))
    args = parser.parse_args()
    model = build_scene()
    home, samples = make_plan(model)
    payload = {
        "schema_version": 1,
        "units": "rad",
        "status": "candidate_requires_preflight",
        "source_urdf": str(DEFAULT_URDF),
        "source_urdf_sha256": hashlib.sha256(DEFAULT_URDF.read_bytes()).hexdigest(),
        "assumptions": {
            "hands_removed": True,
            "mount_inward_m": 0.06,
            "hfov_deg": 70,
            "board_size_m": [0.8, 0.6],
            "waist_positions_rad": [0.6, -0.6, 0.1, 0],
            "collision_checked": False,
        },
        "arms": {},
    }
    for side in ("left", "right"):
        names = [f"arm_{side}_link{i}_joint" for i in range(1, 8)]
        joints = [model.joint(name).id for name in names]
        addresses = model.jnt_qposadr[joints]
        payload["arms"][side] = {
            "joint_names": names,
            "lower_rad": model.jnt_range[joints, 0].tolist(),
            "upper_rad": model.jnt_range[joints, 1].tolist(),
            "start_rad": home[addresses].tolist(),
            "poses": [
                {
                    "name": f"{i + 1:02d}_{sample.label}",
                    "positions_rad": sample.qpos[addresses].tolist(),
                }
                for i, sample in enumerate(s for s in samples if s.side == side)
            ],
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Exported candidate only: {args.output.resolve()}")


if __name__ == "__main__":
    main()
