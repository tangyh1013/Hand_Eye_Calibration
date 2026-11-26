"""Load and sample the exported, simulation-only wrist calibration trajectory."""

import hashlib
import json

import numpy as np
from sim.Wrist_calibration.camera_geometry import validate_manifest
from sim.Wrist_calibration.coverage_metrics import coverage_history


class CalibrationMotion:
    def __init__(self, path, model, urdf, pose_config):
        self.plan = json.loads(path.read_text())
        validate_manifest(self.plan)
        if (
            self.plan.get("format") != "sw1_wrist_calibration_preview_v1"
            or self.plan.get("simulation_only") is not True
        ):
            raise ValueError("Expected a simulation-only wrist calibration plan")
        for source, key in (
            (urdf, "source_urdf_sha256"),
            (pose_config, "pose_config_sha256"),
        ):
            if hashlib.sha256(source.read_bytes()).hexdigest() != self.plan[key]:
                raise ValueError(f"Plan no longer matches {source}")
        if self.plan["joint_names"] != [model.joint(i).name for i in range(model.njnt)]:
            raise ValueError("Trajectory joint order does not match the scene")
        np.testing.assert_allclose(
            self.plan["board"]["center_base_m"],
            model.body("calibration_board").pos,
            atol=1e-10,
        )
        self.segments = self.plan["segments"]
        self.initial = np.asarray(self.plan["initial_qpos"], dtype=float)
        self.targets = np.array([s["target_qpos"] for s in self.segments])
        if self.initial.shape != (model.nq,) or self.targets.shape != (
            len(self.segments),
            model.nq,
        ):
            raise ValueError("Invalid trajectory dimensions")
        self.origins = np.vstack((self.initial, self.targets[:-1]))
        self.moves = np.array([s["move_s"] for s in self.segments])
        self.holds = np.array([s["hold_s"] for s in self.segments])
        values = np.concatenate(
            (self.targets.ravel(), self.initial, self.moves, self.holds)
        )
        if (
            not np.isfinite(values).all()
            or np.any(self.moves <= 0)
            or np.any(self.holds < 0)
        ):
            raise ValueError("Trajectory contains invalid numbers or durations")
        positions = np.vstack((self.initial, self.targets))
        if np.any(positions < model.jnt_range[:, 0]) or np.any(
            positions > model.jnt_range[:, 1]
        ):
            raise ValueError("Trajectory exceeds a model joint limit")
        self.ends = np.cumsum(self.moves + self.holds)
        self.starts = np.r_[0.0, self.ends[:-1]]
        self.duration = float(self.ends[-1])
        np.testing.assert_allclose(self.duration, self.plan["total_duration_s"])
        self.coverage = {
            side: coverage_history(self.plan, side)[2] for side in ("left", "right")
        }

    def coverage_at(self, elapsed):
        """Replay saved fit-capture coverage; seeking/restarting never retains pixels."""
        result = {}
        for side, history in self.coverage.items():
            count = int(
                np.searchsorted([h["time_s"] for h in history], elapsed, side="right")
            )
            result[side] = {
                "fit_capture_count": count,
                "fit_union_fraction": history[count - 1]["fraction"] if count else 0.0,
            }
        return result

    def sample(self, elapsed):
        """Return joint angles and a display status, without stepping dynamics."""
        elapsed = float(np.clip(elapsed, 0, self.duration))
        index = min(
            int(np.searchsorted(self.ends, elapsed, side="right")), len(self.ends) - 1
        )
        local = elapsed - self.starts[index]
        u = np.clip(local / self.moves[index], 0, 1)
        blend = u**3 * (10 + u * (-15 + 6 * u))
        qpos = self.origins[index] + blend * (self.targets[index] - self.origins[index])
        segment = self.segments[index]
        phase = (
            "DONE"
            if elapsed >= self.duration
            else "MOVE"
            if local < self.moves[index]
            else "HOLD"
        )
        capture = segment["capture"]
        target = (
            f"{capture['index']}/{self.plan['statistics'][segment['side']]['capture_count']} {capture['use'].upper()}"
            if capture
            else "RETURN TO POSE2"
        )
        status = f"{segment['side'].upper()} {target} | {phase} | {elapsed:.0f}/{self.duration:.0f} s"
        return qpos, status
