"""Measured standstill checks shared by read-only preview and SDK control."""
from collections import deque
import threading
import time

import numpy as np
from eno_runtime.lifecycle import ThreadResident


FEEDBACK_MAX_AGE_NS = 200_000_000
STANDSTILL_NS = 1_000_000_000
EXPOSURE_SETTLE_NS = 200_000_000


def window_rows(history, begin_ns, end_ns):
    rows = []
    for row in reversed(history):
        stamp = row['host_ns']
        if stamp < begin_ns:
            break
        if stamp <= end_ns:
            rows.append(row)
    return rows[::-1]


def measure_standstill(rows, begin_ns, *, odometry, simulation=False):
    if len(rows) < 2 or rows[0]['host_ns'] > begin_ns + 30_000_000:
        return None, '等待读取一整秒的连续反馈'
    stamps = [r['host_ns'] for r in rows]
    if max(np.diff(stamps)) > 50_000_000:
        return None, '停稳窗口内反馈间隔超过 50 ms'

    if 'steer_position' in rows[-1]:
        steer = np.asarray([r['steer_position'] for r in rows])
        sv = np.asarray([r['steer_velocity'] for r in rows])
        wv = np.asarray([r['wheel_velocity'] for r in rows])
        if not np.isfinite([steer, sv, wv]).all():
            return None, '底盘电机反馈数值无效'
        if np.max(np.ptp(steer, axis=0)) > .002 or np.max(np.abs(sv.mean(axis=0))) > .01:
            return None, '底盘转向电机还在运动'
        if np.max(np.abs(wv)) > .01:
            return None, '底盘驱动轮还在运动'
        if any(r.get('parking_phase') in ('parking', 'releasing') for r in rows):
            return None, '车轮驻车状态正在切换'
        if any(r.get('parking_phase') == 'parked' and
               np.max(np.abs(np.asarray(r['steer_position'])-r['requested_steer'])) >= .01 for r in rows):
            return None, '驻车转向角尚未到位'

    q = np.asarray([r['position'] for r in rows])
    dq = np.asarray([r['velocity'] for r in rows])
    if not np.isfinite([q, dq]).all():
        return None, '腰部电机反馈数值无效'
    span = np.max(np.ptp(q, axis=0))
    if span > (.002 if simulation else .0005):
        return None, f'腰部编码器位置变化 {1000*span:.2f} mrad，尚未停稳'
    if simulation:
        if np.max(np.abs(dq.mean(axis=0))) > .003:
            return None, '仿真腰部还在运动'
    else:
        velocity = np.abs(dq)
        peak = np.max(velocity)
        # Use encoder position plus sustained speed to distinguish isolated estimator noise.
        if peak > .02 or (peak > .01 and np.max(np.quantile(velocity, .95, axis=0)) > .01):
            return None, f'腰部速度仍超限（峰值 {peak:.4f} rad/s）'

    if odometry:
        if any(r['pose'] is None for r in rows):
            return None, '等待有效里程计反馈'
        twist = np.asarray([r['twist'] for r in rows])
        pose = np.asarray([r['pose'] for r in rows])
        if not np.isfinite([twist, pose]).all():
            return None, '底盘里程计数值无效'
        yaw_rate = abs(twist[:, 2].mean()) if simulation else np.max(np.abs(twist[:, 2]))
        yaw = (pose[:, 2]-pose[0, 2]+np.pi) % (2*np.pi)-np.pi
        if (np.max(np.linalg.norm(twist[:, :2], axis=1)) > .003 or yaw_rate > .005
                or np.max(np.ptp(pose[:, :2], axis=0)) > .001 or np.max(np.abs(yaw)) > .001):
            return None, '底盘里程计显示尚未停稳'
    return (stamps[0], stamps[-1]), '底盘和腰部已连续停稳'


class PreviewFeedback(ThreadResident):
    """Subscribe to measured motors only. Preview never opens a command publisher."""

    def __init__(self, interface, sdk):
        super().__init__('calibration-preview-feedback')
        self.interface = interface
        self.sdk = sdk
        self.history = deque(maxlen=300)
        self.lock = threading.Lock()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_):
        self.request_stop()
        self.close()

    def stationary_status(self):
        if self.failure is not None:
            return None, f'无法读取机器人反馈（{self.failure}）'
        with self.lock:
            if not self.history:
                return None, '等待 rt/lowstate 电机反馈'
            end_ns = self.history[-1]['host_ns']
            if not 0 <= time.monotonic_ns()-end_ns <= FEEDBACK_MAX_AGE_NS:
                return None, 'rt/lowstate 电机反馈已过期'
            begin_ns = end_ns - STANDSTILL_NS
            rows = window_rows(self.history, begin_ns, end_ns)
        return measure_standstill(rows, begin_ns, odometry=False)

    def run(self):
        from cyclonedds.core import Policy, Qos
        from cyclonedds.sub import DataReader, Subscriber
        from cyclonedds.topic import Topic
        from dds_msg import LowState_
        from eno_sdkpy.joints import lowstate_slot
        from stark_sdk_py.control.mobile_base_joints import KINEMATIC_MOTOR_INDICES
        from stark_sdk_py.dds import DdsConfig, DdsConnection

        base, base_dof = lowstate_slot(self.sdk, 'mobile_base')
        waist, waist_dof = lowstate_slot(self.sdk, 'waist')
        if base_dof != 8 or waist_dof != 4:
            raise ValueError('标定预检需要八路底盘和四路腰部反馈')
        indices = [base+i for i in KINEMATIC_MOTOR_INDICES] + list(range(waist, waist+waist_dof))
        qos = Qos(Policy.Reliability.BestEffort, Policy.Durability.Volatile, Policy.History.KeepLast(1))
        previous = None
        with DdsConnection(DdsConfig(self.interface)) as connection:
            participant = connection.participant
            reader = DataReader(Subscriber(participant), Topic(participant, 'rt/lowstate', LowState_, qos=qos), qos=qos)
            self.ready.set()
            while not self.stop_event.is_set():
                for state in reader.take(N=1):
                    if not isinstance(state, LowState_):
                        continue
                    source = (int(state.reserve[0]) << 32) | int(state.tick)
                    if source <= 0 or source == previous:
                        continue
                    received = time.monotonic_ns()
                    q = [float(state.motor_state[i].q) for i in indices]
                    dq = [float(state.motor_state[i].dq) for i in indices]
                    with self.lock:
                        if previous is not None and source < previous:
                            self.history.clear()
                        if np.isfinite([q, dq]).all():
                            self.history.append(dict(host_ns=received, steer_position=q[:4],
                                steer_velocity=dq[:4], wheel_velocity=dq[4:8], position=q[8:], velocity=dq[8:]))
                        else:
                            self.history.clear()
                    previous = source
                self.stop_event.wait(.01)
