"""Exercise the actual SDK packet-aggregation domain without starting DDS."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json
import subprocess
import tempfile
import unittest

import yaml

from real.common.replay import SDK_ROOT
from real.Wrist_calibration.sim_to_real_plan import prepare_plan

ROOT = Path(__file__).resolve().parents[1] / "Wrist_calibration"
SDK = SDK_ROOT
PLAN = (
    ROOT.parents[1]
    / "output/sim/Wrist_calibration/artifacts/calibration_motion/trajectory.json"
)


class ArmOnlyBridgeTests(unittest.TestCase):
    def test_sdk_aggregation_leaves_non_arm_fields_zero_at_start_move_and_brake(self):
        self.check_aggregation_scope("arms_only_busi.yaml", 12)

    def test_right_only_bridge_leaves_left_waist_base_and_hand_fields_zero(self):
        self.check_aggregation_scope("../Head_calibration/right_arm_only_busi.yaml", 19)

    def test_head_dual_home_bridge_never_populates_waist_base_or_hand_fields(self):
        self.check_aggregation_scope("../Head_calibration/arms_only_busi.yaml", 12)

    def check_aggregation_scope(self, filename, first_motor):
        bridge = yaml.safe_load((ROOT / filename).read_text())["pc_bridge"]
        rows = []
        for slot in bridge["slots"]:
            rows.append(
                'config.slots.push_back({"%s", %d, %d, %d});'
                % (
                    slot["name"],
                    slot["shm_slot_index"],
                    slot["global_start_idx"],
                    slot["dof"],
                )
            )
        source = r"""
#include "bridge_domain.h"
#include <cassert>
int main() {
    bridge::PcConfig config;
    SLOT_SETUP
    bridge::BridgeState state(config);
    bridge::FeedbackSample feedback{};
    for (auto& joint : feedback.joints) joint.position = 0.7f;
    state.update_feedback(feedback, [](const auto&) {});
    auto check = [](const auto& frame) {
        for (int i=0; i<35; ++i) {
            const auto& c=frame[i];
            if (i>=FIRST_MOTOR && i<26) { assert(c.mode==1); continue; }
            assert(c.mode==0 && c.reserve==0);
            assert(c.joint.position==0 && c.joint.velocity==0 && c.joint.torque==0);
            assert(c.joint.kp==0 && c.joint.kd==0);
        }
    };
    check(state.output(1, false)); // Initial holds, before controller commands.
    for (const auto& slot : config.slots) {
        state.update_command(slot, [&](auto, auto& frame, auto& ns) {
            ns=2;
            for(int i=0; i<slot.dof; ++i)
                frame[slot.global_start_idx+i]={1, {0.3f,0.1f,1.f,400.f,40.f},0};
            return 1;
        });
    }
    check(state.output(3, false)); // Motion/unchanged last command.
    check(state.output(4, true));  // Stop/close brake frame before SDK Hold.
}
""".replace("SLOT_SETUP", "\n".join(rows)).replace("FIRST_MOTOR", str(first_motor))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "scope.cpp"
            path.write_text(source)
            binary = Path(temp) / "scope"
            subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-O2",
                    "-I",
                    str(SDK / "src/stark_sdk_py/control/dds_bridge/include"),
                    str(path),
                    "-o",
                    str(binary),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run([str(binary)], check=True, capture_output=True, text=True)

    def test_default_full_body_bridge_and_disabled_hold_are_rejected(self):
        original = yaml.safe_load((ROOT / "arms_only_busi.yaml").read_text())
        for mutate in (
            lambda b: b["pc_bridge"]["slots"].append(
                {"name": "waist", "shm_slot_index": 1, "global_start_idx": 8, "dof": 4}
            ),
            lambda b: b["pc_bridge"].__setitem__("enable_control_state_api", False),
        ):
            with tempfile.TemporaryDirectory() as temp:
                temp = Path(temp)
                config = json.loads((ROOT / "robot_config.json").read_text())
                path = temp / "robot.json"
                path.write_text(json.dumps(config))
                bridge = json.loads(json.dumps(original))
                mutate(bridge)
                (temp / "arms_only_busi.yaml").write_text(yaml.safe_dump(bridge))
                with self.assertRaises(ValueError):
                    prepare_plan(PLAN, path, SDK)


if __name__ == "__main__":
    unittest.main()
