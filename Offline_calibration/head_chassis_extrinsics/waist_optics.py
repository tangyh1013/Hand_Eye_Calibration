"""Fit the rear four-camera offline model with waist and head projection corrections."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .geometry import parent_poses
from .solver import Problem


class WaistOpticsProblem(Problem):
    """Preserve the nominal joint chain and add four gains and eight optical terms."""

    def __init__(self, dataset):
        super().__init__(dataset)
        self.reference_q = np.array(
            [joint["reference_qpos"] for joint in self.nominal["chain"]]
        )
        self.head_indices = [
            index for index, name in enumerate(self.cameras) if name.startswith("head_")
        ]
        if len(self.reference_q) != 4 or len(self.head_indices) != 2:
            raise ValueError("Expected four waist axes and two head cameras")

    def prediction(self, parameters, split="train"):
        data = self.data[split]
        mounts, offsets, boards = self.decode(parameters[: self.count])
        gains = 1 + parameters[self.count : self.count + 4]
        q = self.reference_q + gains * (data["q"] - self.reference_q) + offsets
        transforms = parent_poses(q, self.nominal) @ mounts[None]
        camera = transforms[data["frame_index"], data["camera_index"]]
        board = boards[data["board_index"]]
        points = np.einsum("nij,nj->ni", board[:, :3, :3], data["object"])
        points += board[:, :3, 3]
        xyz = np.einsum(
            "nji,nj->ni", camera[:, :3, :3], points - camera[:, :3, 3]
        )
        uv = xyz[:, :2] / np.maximum(xyz[:, 2:3], 0.01)
        optics = parameters[self.count + 4 :].reshape(-1, 4)
        for index, (dfx, dfy, k1, k2) in zip(self.head_indices, optics):
            mask = data["camera_index"] == index
            u = uv[mask]
            radius2 = np.sum(u * u, axis=1, keepdims=True)
            uv[mask] = u * [1 + dfx, 1 + dfy] * (1 + k1 * radius2 + k2 * radius2**2)
        pixels = uv * [self.K[0, 0], self.K[1, 1]] + self.K[:2, 2]
        pixels += np.maximum(0.02 - xyz[:, 2:3], 0) * 10000
        return pixels, xyz[:, 2]


def fit_candidate(dataset, initial_fit):
    problem = WaistOpticsProblem(dataset)
    initial = json.loads(Path(initial_fit).read_text(encoding="utf-8"))
    parameters = np.asarray(initial["parameters"], dtype=float)
    if parameters.shape != (problem.count,) or not np.isfinite(parameters).all():
        raise ValueError("Expected finite parameters from the fixed-intrinsics fit")
    if initial["station_ids"] != problem.station_ids:
        raise ValueError("Initial fit and dataset must have the same station order")
    if list(initial["camera_transforms"]) != list(problem.cameras):
        raise ValueError("Initial fit and dataset must have the same camera order")
    mounts, offsets, boards = problem.decode(parameters)
    if (
        not np.allclose(mounts, [initial["camera_transforms"][c] for c in problem.cameras])
        or not np.allclose(offsets, initial["joint_offsets_rad"])
        or not np.allclose(boards, [initial["board_transforms"][str(s)] for s in problem.station_ids])
    ):
        raise ValueError("Initial fit must use the same nominal and station initialization")

    bounds = np.r_[
        np.tile([0.08] * 3 + [0.15] * 3, len(problem.cameras)),
        [0.08] * 2,
        np.tile([0.25] * 6, len(problem.station_ids)),
        [0.10] * 4,
        np.tile([0.12, 0.12, 0.30, 0.30], len(problem.head_indices)),
    ]
    step_scale = np.r_[
        np.tile([0.02] * 3 + [0.04] * 3, len(problem.cameras)),
        [0.02] * 2,
        np.tile([0.10] * 6, len(problem.station_ids)),
        [0.05] * 4,
        np.tile([0.03, 0.03, 0.10, 0.10], len(problem.head_indices)),
    ]
    start = np.clip(
        np.r_[parameters, np.zeros(4 + 4 * len(problem.head_indices))],
        -bounds + 1e-10,
        bounds - 1e-10,
    )
    fit = least_squares(
        problem.residual, start, bounds=(-bounds, bounds), x_scale=step_scale,
        loss="soft_l1", f_scale=1.0, max_nfev=120, ftol=1e-9, xtol=1e-9,
        gtol=1e-8,
    )
    p = fit.x
    mounts, offsets, boards = problem.decode(p[: problem.count])
    singular = np.linalg.svd(fit.jac, compute_uv=False)
    return {
        "candidate": True,
        "model": "waist scale and per-head rectified projection corrections",
        "parameters": p.tolist(),
        "camera_transforms": dict(zip(problem.cameras, mounts.tolist())),
        "board_transforms": dict(zip(map(str, problem.station_ids), boards.tolist())),
        "joint_scales": (1 + p[problem.count : problem.count + 4]).tolist(),
        "joint_offsets_rad": offsets.tolist(),
        "head_optical_residual_parameters": p[problem.count + 4 :].tolist(),
        "train": problem.metrics(p, "train"),
        "validation": problem.metrics(p, "validation"),
        "success": bool(fit.success),
        "message": fit.message,
        "rank": int(np.count_nonzero(singular > singular[0] * 1e-7)),
        "count": len(p),
        "active_bound_indices": np.flatnonzero(fit.active_mask).tolist(),
        "model_definition": {
            "joint_angle": "q_ref + scale*(q_measured-q_ref) + offset",
            "head_projection": "u=XY/Z; u_corr=u*[1+dfx,1+dfy]*(1+k1*dot(u,u)+k2*dot(u,u)**2); pixel=rectified_f*u_corr+rectified_c",
            "optics_parameter_order_per_camera": ["dfx", "dfy", "k1", "k2"],
            "parameter_camera_order": list(problem.cameras),
            "optics_camera_order": [problem.cameras[i] for i in problem.head_indices],
            "validation_scope": "Held-out poses from the same acquisition.",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--initial-fit", type=Path, required=True, help="Fixed-intrinsics calibration.json")
    parser.add_argument("--output", type=Path, required=True, help="New candidate JSON file")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output already exists")
    result = fit_candidate(args.dataset, args.initial_fit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Fit RMS {result['train']['rms_px']:.3f} px")
    print(f"Held-out RMS {result['validation']['rms_px']:.3f} px")
    print(f"Rank {result['rank']}/{result['count']}; candidate saved to {args.output}")


if __name__ == "__main__":
    main()
