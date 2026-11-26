"""Search around verified right-arm captures to fill gaps left by global sampling."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import hashlib
import json

import numpy as np

from sim.Head_calibration.head_camera_scene import build_scene
from sim.Head_calibration.head_camera_motion import SceneChecks
from sim.Head_calibration.head_camera_site_limits import SITE_CONSTRAINTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Global candidate NPZ")
    parser.add_argument(
        "--captures",
        type=Path,
        required=True,
        help="Directory with saved capture JSON records",
    )
    parser.add_argument("--seed-count", type=int, default=89)
    parser.add_argument("--sample-power", type=int, default=17)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.seed_count < 1 or not 1 <= args.sample_power <= 22:
        parser.error(
            "Use a new output file, positive seed count, and sample power 1–22"
        )
    _, model, data = build_scene()
    checks = SceneChecks(model, data)
    records = [json.loads(p.read_text()) for p in sorted(args.captures.glob("*.json"))]
    seeds = np.array(
        [r["qpos"] for r in records if r["use"] == "fit" and checks.within_limits(r["qpos"])][: args.seed_count]
    )
    if len(seeds) != args.seed_count:
        parser.error("Not enough fitting capture records")
    stored = np.load(args.base, allow_pickle=False)
    if json.loads(str(stored["optics"])) != checks.projection.metadata():
        raise ValueError("Base cache optics differ from current scene")
    rng = np.random.default_rng(20261126)
    scales = [0.025, 0.06, 0.12, 0.24]
    count = 2**args.sample_power
    accepted = []
    for i in range(count):
        q = seeds[rng.integers(len(seeds))] + rng.normal(0, scales[i % 4], 7)
        if np.any(q < checks.lo) or np.any(q > checks.hi):
            continue
        if checks.capture(q) is not None:
            accepted.append(q)
        if (i + 1) % 32768 == 0:
            print(
                f"Refinement {i + 1}/{count}, feasible additions {len(accepted)}",
                flush=True,
            )
    base_q = stored["q"]
    base_q = base_q[np.isfinite(base_q).all(1) & (base_q >= checks.lo).all(1) & (base_q <= checks.hi).all(1)]
    q = np.concatenate([base_q, np.array(accepted).reshape(-1, 7)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        q=q,
        samples=int(stored["samples"]) + count,
        optics=str(stored["optics"]),
        site_constraints=json.dumps(SITE_CONSTRAINTS),
        refinement=json.dumps(
            {
                "base_sha256": hashlib.sha256(args.base.read_bytes()).hexdigest(),
                "seed_qpos": seeds.tolist(),
                "random_seed": 20261126,
                "gaussian_scales_rad": scales,
                "samples": count,
                "accepted": len(accepted),
                "base_candidates_within_limits": len(base_q),
            }
        ),
    )
    print(f"Saved {len(q)} candidates to {args.output}", flush=True)


if __name__ == "__main__":
    main()
