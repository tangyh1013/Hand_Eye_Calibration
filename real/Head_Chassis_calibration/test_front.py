"""Offline integration of the actual controller phases. No DDS/device imports."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from real.Head_Chassis_calibration.front_plan import (
    CAMERAS,
    HOME,
    anchor_stations,
    load_plan,
    require_front_channels,
)
from real.Head_Chassis_calibration.front_base import (
    Parking,
    WheelOdometry,
    ArmPose2Guard,
)
from real.Head_Chassis_calibration.front_runtime import Driver
from real.Head_Chassis_calibration.front_config import prepare
from real.Head_Chassis_calibration.plan import SDK_ROOT
from real.Head_Chassis_calibration.cameras import select_frames


def state(q, clock, velocity=None):
    return SimpleNamespace(
        position=np.array(q),
        velocity=np.zeros(len(q)) if velocity is None else np.array(velocity),
        torque=np.zeros(len(q)),
        motor_status=np.full(len(q), 0x27, dtype=np.uint32),
        temperature=np.full((len(q), 2), 25.0),
        tick=clock[0],
        published_monotonic_ns=clock[0],
        sample_tick=clock[0],
    )


class Waist:
    def __init__(self, clock):
        self.q = HOME.copy()
        self.clock = clock
        self.max_v = self.max_a = 0.0

    def get_state(self):
        return state(self.q, self.clock)

    def set_positions(self, q, *, velocities, accelerations):
        self.q = np.array(q)
        self.max_v = max(self.max_v, np.max(np.abs(velocities)))
        self.max_a = max(self.max_a, np.max(np.abs(accelerations)))


class Base:
    def __init__(self, clock):
        self.steer = np.zeros(4)
        self.twist = np.zeros(3)
        self.clock = clock
        self.post_processor = SimpleNamespace(
            estimate_twist=lambda v, q: self.twist.copy()
        )
        self.max_linear = self.max_angular = 0.0

    def get_state(self):
        return state(
            np.r_[self.steer, np.zeros(4)],
            self.clock,
            np.r_[np.zeros(4), np.full(4, np.linalg.norm(self.twist) / 0.065)],
        )

    def hard_stop(self):
        self.twist[:] = 0

    def reset_post_process(self, **kw):
        self.twist[:] = 0

    def set_steer_and_wheel(self, q, v, **kw):
        np.testing.assert_array_equal(v, np.zeros(4))
        self.steer = np.array(q)
        self.twist[:] = 0

    def set_twist(self, *v, dt, smooth):
        assert smooth is True
        self.twist = np.array(v)
        self.max_linear = max(self.max_linear, np.linalg.norm(v[:2]))
        self.max_angular = max(self.max_angular, abs(v[2]))


class Writer:
    def __init__(self):
        self.count = 0
        self.error = None
        self.events = []

    def observe_feedback(self, states):
        pass

    def submit(self, event):
        self.events.append(event)
        self.count += 1


def setup_driver(tmp_path, monkeypatch):
    plan = load_plan()
    settings, limits = prepare(plan, SDK_ROOT, tmp_path)
    clock = [1_000_000_000]
    monkeypatch.setattr(
        "real.Head_Chassis_calibration.front_runtime.time.monotonic_ns",
        lambda: clock[0],
    )
    writer = Writer()
    base = Base(clock)
    waist = Waist(clock)
    driver = Driver(
        plan, settings, limits, writer, SimpleNamespace(check=lambda: None), 1.0
    )
    loop = SimpleNamespace(dt=0.01, stop=lambda: None)
    return plan, driver, loop, base, waist, clock, writer


def test_all_96_stops_use_actual_runtime_and_return_waist(tmp_path, monkeypatch):
    plan, driver, loop, base, waist, clock, writer = setup_driver(tmp_path, monkeypatch)
    phases = set()
    for _ in range(240000):
        clock[0] += 10_000_000
        driver(loop, base, waist)
        phases.add(driver.phase)
        if driver.done:
            break
    assert driver.done and writer.count == 96
    assert {"startup", "park", "release", "drive", "waist", "saving"} <= phases
    assert [e["id"] for e in writer.events] == [r["id"] for r in plan.rows]
    assert sum(e["split"] == "validation" for e in writer.events) == 24
    assert all(e["stable_duration_s"] >= 2.0 for e in writer.events)
    np.testing.assert_allclose(waist.q, HOME, atol=1e-12)
    assert waist.max_v <= 0.15 + 1e-9 and waist.max_a <= 0.3 + 1e-9
    assert base.max_linear <= 0.08 + 1e-9 and base.max_angular <= 0.08 + 1e-9
    assert len({e["station_id"] for e in writer.events}) == 12


@pytest.mark.parametrize(
    "fault", ["stale", "temperature", "drive", "tracking", "writer", "period"]
)
def test_faults_stop_before_next_command(tmp_path, monkeypatch, fault):
    _, driver, loop, base, waist, clock, writer = setup_driver(tmp_path, monkeypatch)
    s = waist.get_state()
    if fault == "stale":
        s.published_monotonic_ns = 0
    if fault == "temperature":
        s.temperature[:] = 90
    if fault == "drive":
        s.motor_status[:] = 0x08
    if fault == "tracking":
        s.position[1] += 0.15
    if fault == "writer":
        writer.error = OSError("disk full")
    if fault == "period":
        loop.dt = 0.2
    waist.get_state = lambda: s
    with pytest.raises((RuntimeError, ValueError)):
        driver(loop, base, waist)
    np.testing.assert_array_equal(waist.q, HOME)


def test_reference_roles_are_not_inferred_from_rear_channels():
    cfg = json.loads(json.dumps(load_plan().hardware))
    with pytest.raises(ValueError, match="unbound"):
        require_front_channels(cfg)
    cfg["camera_ids"].update(
        chassis_front_left="chassis_left", chassis_front_right="chassis_right"
    )
    with pytest.raises(ValueError, match="rear"):
        require_front_channels(cfg)
    cfg["camera_ids"].update(
        chassis_front_left="verified_front_l", chassis_front_right="verified_front_r"
    )
    assert len(require_front_channels(cfg)) == 4


def test_first_station_is_anchored_and_other_station_offsets_rotate():
    p = load_plan()
    origin = np.array([2.0, 3.0, 0.7])
    targets = anchor_stations(p.rows, origin)
    np.testing.assert_allclose(targets[0], origin)
    assert np.isclose(np.linalg.norm(targets[3][:2] - origin[:2]), 0.6)
    assert np.isclose(targets[2][2] - origin[2], np.deg2rad(24))


def test_real_skew_bound_is_ten_ms():
    frames = {
        n: [{"exposure_monotonic_ns_estimate": 1_000_000_000 + i * 2_000_000}]
        for i, n in enumerate(CAMERAS)
    }
    assert (
        len(select_frames(frames, 1_000_000_000, 1_100_000_000, CAMERAS, 10_000_000))
        == 4
    )
    frames[CAMERAS[-1]][0]["exposure_monotonic_ns_estimate"] = 1_011_000_000
    with pytest.raises(RuntimeError, match="10 ms"):
        select_frames(frames, 1_000_000_000, 1_100_000_000, CAMERAS, 10_000_000)


def test_odometry_and_arm_guard_reject_discontinuity():
    o = WheelOdometry()
    o.update(1_000_000_000, [0, 0, 0])
    with pytest.raises(RuntimeError, match="discontinuity"):
        o.update(2_000_000_000, [0, 0, 0])
    with pytest.raises(RuntimeError, match="pose2"):
        ArmPose2Guard().check(
            {"received_monotonic_ns": 1, "arm_position_rad": [0.1] * 14}, 1
        )


def test_parking_never_wraps_through_forbidden_angles():
    p = Parking(
        dict(track_width=0.345424, wheel_base=0.438045, wheel_radius=0.065, y_offset=0),
        np.tile([-2.617, 2.617], (4, 1)),
    )
    p.begin(0, np.array([2.5, -2.5, -2.5, 2.5]))
    assert np.all(np.abs(p.target) < 2.617)
    for t in np.linspace(0, p.duration, 30):
        assert np.max(np.abs(p.sample(t)[1])) <= 0.15 + 1e-9


def test_default_cli_only_writes_dry_plan_and_execute_rejects_unbound_front(
    tmp_path, monkeypatch
):
    from real.Head_Chassis_calibration import front_sim_to_real as entry

    monkeypatch.setattr(entry, "PROJECT_ROOT", tmp_path)

    def forbidden(*args, **kw):
        raise AssertionError("Hardware execution is forbidden in this test")

    monkeypatch.setattr(entry, "execute", forbidden)
    output = tmp_path / "output" / "test"
    entry.main(["--output", str(output)])
    report = json.loads((output / "run_report.json").read_text())
    assert (
        report["completed"]
        and report["captures"] == 96
        and not report["hardware_opened"]
    )
    with pytest.raises(ValueError, match="unbound"):
        entry.main(["--execute"])
