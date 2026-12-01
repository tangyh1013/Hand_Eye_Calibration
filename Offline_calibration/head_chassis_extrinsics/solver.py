"""Offline joint calibration. Reads only nominal.json and measured observations.json."""

import json
import time
import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .geometry import corrected, parent_poses, camera_order
from .frame_contract import resolve, station_id, validate_observation_domains
from .planar_board import pose_candidates


class Problem:
    def __init__(self, dataset):
        self.nominal = json.loads((dataset / "nominal.json").read_text())
        self.cameras = camera_order(self.nominal)
        self.frame_contract = resolve(self.nominal)
        if len(self.cameras) != 4:
            raise ValueError("Expected four cameras")
        observations = json.loads((dataset / "observations.json").read_text())
        if not observations["complete"]:
            raise ValueError("Incomplete dataset")
        self.frames = observations["frames"]
        if len(self.frames) != 96 or len({f["id"] for f in self.frames}) != 96:
            raise ValueError("Expected 96 distinct capture records")
        for f in self.frames:
            q = np.asarray(f["q_rad"], float)
            if (
                q.shape != (4,)
                or not np.isfinite(q).all()
                or f["split"] not in ("train", "validation")
            ):
                raise ValueError(
                    "Invalid measured joint vector or train/validation split"
                )
            if set(f["cameras"]) != set(self.cameras):
                raise ValueError("Four named camera records required")
            for r in f["cameras"].values():
                if not r["accepted"]:
                    continue
                obj = np.asarray(r["object_points"], float)
                uv = np.asarray(r["pixels"], float)
                if (
                    obj.shape != (88, 3)
                    or uv.shape != (88, 2)
                    or not np.isfinite(obj).all()
                    or not np.isfinite(uv).all()
                ):
                    raise ValueError("Expected 88 finite checkerboard correspondences")
        for station in range(12):
            records = [f for f in self.frames if station_id(f) == station]
            if (
                len(records) != 8
                or sum(f["split"] == "validation" for f in records) != 2
            ):
                raise ValueError(
                    "Each of 12 stations must have 6 training and 2 held-out poses"
                )
        self.source_domain = validate_observation_domains(self.frames)
        self.frames = [
            dict(f, station_id=station_id(f), board_id=station_id(f))
            for f in self.frames
        ]
        self.K = np.array(self.nominal["rectified_K"])
        self.camera_nominal = np.array(
            [self.nominal["cameras"][n] for n in self.cameras]
        )
        self.station_ids = sorted(
            {r["station_id"] for r in self.frames if r["split"] == "train"}
        )
        self.board_ids = (
            self.station_ids
        )  # Legacy report/API alias; one fixed board across stations.
        self.board_initial = []
        self.initialization = []
        for identity in self.station_ids:
            candidates = []
            for f in self.frames:
                if f["split"] != "train" or f["station_id"] != identity:
                    continue
                for ci, name in enumerate(self.cameras[:2]):
                    record = f["cameras"][name]
                    if not record["accepted"]:
                        continue
                    poses = pose_candidates(record, self.K)
                    if poses:
                        rms, T = min(poses, key=lambda x: x[0])
                        parents = parent_poses(f["q_rad"], self.nominal)[0]
                        candidates.append(
                            (
                                parents[ci] @ self.camera_nominal[ci] @ T,
                                f["id"],
                                name,
                                rms,
                            )
                        )
            if not candidates:
                raise ValueError(
                    f"No measured PnP initialization for station {identity}"
                )
            transforms = np.array([a[0] for a in candidates])
            B = np.eye(4)
            B[:3, :3] = Rotation.from_matrix(transforms[:, :3, :3]).mean().as_matrix()
            B[:3, 3] = np.median(transforms[:, :3, 3], axis=0)
            self.board_initial.append(B)
            self.initialization.append(
                {
                    "board_id": identity,
                    "method": "median bottom-camera PnP translations and mean rotations, using nominal camera mounts",
                    "samples": [
                        {"frame": a[1], "camera": a[2], "pnp_rms_px": a[3]}
                        for a in candidates
                    ],
                }
            )
        self.board_initial = np.array(self.board_initial)
        self.count = 26 + 6 * len(self.board_ids)
        self.data = {split: self.flatten(split) for split in ["train", "validation"]}
        for i, name in enumerate(self.cameras):
            if not np.any(self.data["train"]["camera_index"] == i):
                raise ValueError("No training observations for " + name)
            if not np.any(self.data["validation"]["camera_index"] == i):
                raise ValueError("No held-out observations for " + name)

    def correspondences(self, record):
        return np.asarray(record["object_points"], float), np.asarray(
            record["pixels"], float
        )

    def flatten(self, split):
        frames = [r for r in self.frames if r["split"] == split]
        obj = []
        pixels = []
        fi = []
        ci = []
        bi = []
        groups = []
        for i, frame in enumerate(frames):
            for j, name in enumerate(self.cameras):
                record = frame["cameras"][name]
                if not record["accepted"]:
                    continue
                a, b = self.correspondences(record)
                start = len(pixels)
                obj.extend(a)
                pixels.extend(b)
                fi.extend([i] * len(a))
                ci.extend([j] * len(a))
                bi.extend([self.station_ids.index(frame["station_id"])] * len(a))
                groups.append(
                    {
                        "frame": frame["id"],
                        "camera": name,
                        "start": start,
                        "stop": len(pixels),
                    }
                )
        return {
            "q": np.array([r["q_rad"] for r in frames]),
            "object": np.array(obj),
            "pixels": np.array(pixels),
            "frame_index": np.array(fi),
            "camera_index": np.array(ci),
            "board_index": np.array(bi),
            "groups": groups,
        }

    def decode(self, p):
        cams = np.array(
            [
                corrected(T, p[6 * i : 6 * i + 6])
                for i, T in enumerate(self.camera_nominal)
            ]
        )
        offsets = np.array([0, p[24], p[25], 0])
        boards = np.array(
            [
                corrected(T, p[26 + 6 * i : 32 + 6 * i])
                for i, T in enumerate(self.board_initial)
            ]
        )
        return cams, offsets, boards

    def prediction(self, p, split="train"):
        d = self.data[split]
        cams, offsets, boards = self.decode(p)
        poses = parent_poses(d["q"] + offsets, self.nominal) @ cams[None]
        T = poses[d["frame_index"], d["camera_index"]]
        B = boards[d["board_index"]]
        # B and T share THIS station's chassis frame, never global world/map/odom.
        station_points = (
            np.einsum("nij,nj->ni", B[:, :3, :3], d["object"]) + B[:, :3, 3]
        )
        camera = np.einsum("nji,nj->ni", T[:, :3, :3], station_points - T[:, :3, 3])
        uv = camera[:, :2] / np.maximum(camera[:, 2:3], 0.01)
        uv = uv * np.array([self.K[0, 0], self.K[1, 1]]) + self.K[:2, 2]
        uv += np.maximum(0.02 - camera[:, 2:3], 0) * 10000
        return uv, camera[:, 2]

    def residual(self, p, split="train"):
        return (self.prediction(p, split)[0] - self.data[split]["pixels"]).ravel()

    def metrics(self, p, split):
        uv, depth = self.prediction(p, split)
        e = np.linalg.norm(uv - self.data[split]["pixels"], axis=1)
        per_camera = {}
        for i, name in enumerate(self.cameras):
            vals = e[self.data[split]["camera_index"] == i]
            per_camera[name] = {
                "corners": len(vals),
                "rms_px": float(np.sqrt(np.mean(vals**2))),
                "p95_px": float(np.percentile(vals, 95)),
                "max_px": float(vals.max()),
            }
        return {
            "corners": len(e),
            "rms_px": float(np.sqrt(np.mean(e**2))),
            "p95_px": float(np.percentile(e, 95)),
            "max_px": float(e.max()),
            "minimum_depth_m": float(depth.min()),
            "per_camera": per_camera,
        }


def solve(dataset, output):
    from types import SimpleNamespace

    a = SimpleNamespace(dataset=Path(dataset), output=Path(output))
    if a.output.exists():
        raise SystemExit("Fit output exists; retain it and choose a new --output.")
    a.output.mkdir()
    problem = Problem(a.dataset)
    n = problem.count
    lower = np.r_[
        np.tile([-0.08] * 3 + [-0.15] * 3, 4),
        [-0.08] * 2,
        np.tile([-0.25] * 6, len(problem.board_ids)),
    ]
    upper = -lower
    scale = np.r_[
        np.tile([0.02] * 3 + [0.04] * 3, 4),
        [0.02] * 2,
        np.tile([0.1] * 3 + [0.1] * 3, len(problem.board_ids)),
    ]
    static_columns = np.r_[np.arange(24), np.arange(26, n)]
    results = []
    rng = np.random.default_rng(7513)
    for trial in range(1):
        start = np.zeros(n)
        if trial:
            for ci in range(4):
                start[ci * 6 : ci * 6 + 3] = rng.normal(0, 0.004, 3)
                start[ci * 6 + 3 : ci * 6 + 6] = rng.normal(0, np.deg2rad(0.5), 3)
        begin = time.monotonic()

        def staged(z):
            p = start.copy()
            p[static_columns] = z
            return problem.residual(p)

        init = least_squares(
            staged,
            start[static_columns],
            bounds=(lower[static_columns], upper[static_columns]),
            loss="soft_l1",
            f_scale=1.0,
            x_scale=scale[static_columns],
            max_nfev=100,
            ftol=1e-9,
            xtol=1e-9,
            gtol=1e-8,
        )
        start[static_columns] = init.x
        fit = least_squares(
            problem.residual,
            start,
            bounds=(lower, upper),
            loss="soft_l1",
            f_scale=1.0,
            x_scale=scale,
            max_nfev=150,
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-8,
        )
        singular = np.linalg.svd(fit.jac, compute_uv=False)
        cams, offsets, boards = problem.decode(fit.x)
        result = {
            "trial": trial,
            "success": bool(fit.success),
            "message": fit.message,
            "cost": float(fit.cost),
            "nfev": fit.nfev,
            "initialization_nfev": init.nfev,
            "optimality": float(fit.optimality),
            "elapsed_seconds": time.monotonic() - begin,
            "parameters": fit.x.tolist(),
            "camera_transforms": {
                name: cam.tolist() for name, cam in zip(problem.cameras, cams)
            },
            "frame_contract": problem.frame_contract,
            "source_domain": problem.source_domain,
            "board_transform_scope": "station_local_chassis_from_board",
            "station_ids": problem.board_ids,
            "joint_offsets_rad": offsets.tolist(),
            "board_transforms": {
                str(i): B.tolist() for i, B in zip(problem.board_ids, boards)
            },
            "train": problem.metrics(fit.x, "train"),
            "validation": problem.metrics(fit.x, "validation"),
            "jacobian_rank": int(sum(singular > singular[0] * 1e-7)),
            "parameter_count": n,
            "jacobian_singular_values": singular.tolist(),
            "active_bound_indices": np.flatnonzero(fit.active_mask).tolist(),
        }
        results.append(result)
        print(
            json.dumps(
                {
                    k: result[k]
                    for k in [
                        "trial",
                        "success",
                        "cost",
                        "elapsed_seconds",
                        "joint_offsets_rad",
                        "jacobian_rank",
                    ]
                }
            ),
            flush=True,
        )
    best = min(results, key=lambda r: r["cost"])
    (a.output / "calibration.json").write_text(json.dumps(best, indent=2))
    report = {
        "selection": "lowest training robust cost; no truth or validation score used for selection",
        "selected_trial": best["trial"],
        "baseline": {
            s: problem.metrics(np.zeros(n), s) for s in ["train", "validation"]
        },
        "initialization": problem.initialization,
        "nominal_board_initial": problem.board_initial.tolist(),
        "board_ids": problem.board_ids,
        "trials": [
            {
                "trial": r["trial"],
                "cost": r["cost"],
                "success": r["success"],
                "validation_rms_px": r["validation"]["rms_px"],
            }
            for r in results
        ],
    }
    (a.output / "fit_summary.json").write_text(json.dumps(report, indent=2))
    print(
        "selected",
        best["trial"],
        "train RMS",
        best["train"]["rms_px"],
        "validation RMS",
        best["validation"]["rms_px"],
        flush=True,
    )

    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2] / "output"
    if not args.output.resolve().is_relative_to(root.resolve()):
        parser.error("Write calibration results below project output/")
    solve(args.dataset, args.output)


if __name__ == "__main__":
    main()
