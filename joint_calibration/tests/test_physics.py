import json
from pathlib import Path
import cv2
import numpy as np
import pytest
from eno_calibration.adapters.simulation.visual_station import VisualStation
from eno_calibration.checkerboard import object_points
from eno_calibration.application import create_session

ROOT = Path(__file__).resolve().parents[1]


def record(displacement=0.):
    K = np.array([[800., 0, 800], [0, 800, 600], [0, 0, 1]])
    obj = object_points().astype(float)
    r = np.array([3.0, .15, .1])
    t = np.array([.1 + displacement, .1, 2.])
    pixels = cv2.projectPoints(obj, r, t, K, None)[0].reshape(-1, 2)
    entry = dict(accepted=True, pixels=pixels.tolist(), object_points=obj.tolist())
    return K, dict(cameras=dict(left=entry, right=entry))


def test_visual_station_accepts_static_and_rejects_translation():
    K, sample = record()
    check = VisualStation(['left', 'right'], K)
    check.check(sample)
    check.check(sample)
    with pytest.raises(RuntimeError, match='视觉漂移'):
        check.check(record(.004)[1])
    # A failed comparison must not reset the station reference.
    check.check(sample)
    with pytest.raises(RuntimeError):
        check.check(record(.004)[1])


def test_simulation_capture_uses_physical_worker_and_selected_plan(tmp_path, monkeypatch):
    from eno_calibration.adapters.sdkpy import backend
    calls = []
    monkeypatch.setattr(backend, 'HardwareJob', lambda *args: calls.append(args) or object())
    for group in ('front', 'rear'):
        session = create_session(ROOT, group, sessions=tmp_path/group)
        _, dataset = session.backend.capture(session.directory, session.published)
        command, _, receipt = calls[-1]
        assert 'eno_calibration.adapters.simulation.physics_worker' in command
        assert '--experimental-fast' in command
        assert command[command.index('--physics-dt')+1]=='0.0005'
        assert command[command.index('--group') + 1] == group
        assert Path(command[command.index('--root') + 1]) == ROOT.resolve()
        assert json.loads(Path(command[-1]).read_text()) == session.backend.plan
        assert receipt == dataset/'shutdown.json'


def test_physical_capture_uses_corresponding_front_intrinsics_for_each_eye(tmp_path):
    from eno_calibration.adapters.simulation.physics_worker import PhysicalCapture

    front = json.loads((ROOT/'configs/front/hardware.json').read_text())
    names = ('chassis_front_left', 'chassis_front_right', 'head_front_left', 'head_front_right')
    captured = {}
    for i, name in enumerate(names):
        captured[front['camera_ids'][name]] = dict(
            intrinsics=dict(fx=1300.+i, fy=1310.+i, cx=810.+i, cy=631., xi=1.5,
                            k1=.01*i, k2=.2, p1=.001, p2=.002, width=1632, height=1264),
            translation_m=[9., 0., 0.],
        )
    source = tmp_path/'front.json'
    source.write_text(json.dumps(dict(camera_ids=front['camera_ids'], captured=captured)))
    dataset = tmp_path/'dataset'
    capture = PhysicalCapture(ROOT, 'rear', dataset, tmp_path/'preview', front_intrinsics=source)
    for i, name in enumerate(('chassis_left', 'chassis_right', 'head_rear_left', 'head_rear_right')):
        renderer = capture.camera_config['cameras'][name]
        assert renderer['intrinsics']['fx'] == 1300.+i
        assert capture.rectifiers[name].cfg['K'][0][0] == 1300.+i
        assert capture.nominal['native_intrinsics'][name]['D'][0] == .01*i
        assert np.linalg.norm(renderer['parent_from_optical']['position_m']) < 1
    assert json.loads((dataset/'simulation_intrinsics.json').read_text())['front_factory_intrinsics'] == str(source)


def test_forced_simulator_kill_is_not_successful_shutdown(tmp_path, monkeypatch):
    import subprocess
    from types import SimpleNamespace
    from eno_calibration.adapters.simulation import physics_worker as worker

    class Simulator:
        killed = False
        def poll(self): return None
        def terminate(self): pass
        def kill(self): self.killed = True
        def wait(self, timeout=None):
            if not self.killed: raise subprocess.TimeoutExpired('simulator', timeout)
            return -9

    simulator = Simulator()
    monkeypatch.setattr(worker.subprocess, 'Popen', lambda *a, **k: simulator)
    monkeypatch.setattr(worker.fcntl, 'flock', lambda *a: None)
    capture = worker.PhysicalCapture.__new__(worker.PhysicalCapture)
    import time
    capture.started = time.monotonic()
    capture.phase_events = []
    capture.folder = tmp_path
    capture.plan = [{}]
    capture.stop = True
    capture.motion = SimpleNamespace(closed=True, error=None)
    capture.observations = dict(frames=[])
    def cancelled(*a): raise InterruptedError('cancelled')
    capture.wait = cancelled
    with pytest.raises(InterruptedError): capture.run()
    receipt = json.loads((tmp_path/'shutdown.json').read_text())
    assert simulator.killed and receipt['cancelled'] and not receipt['closed']


def test_stale_exposure_skips_image_processing(monkeypatch):
    from eno_calibration.adapters.simulation import physics_worker as worker
    capture=worker.PhysicalCapture.__new__(worker.PhysicalCapture)
    capture.frame=lambda:(1,json.dumps(dict(simulation_time_s=9.,source_time_s=9.,sequence=1)),{})
    monkeypatch.setattr(worker,'detect',lambda *_:pytest.fail('Stale exposure must not be processed'))
    assert capture.images(min_stamp=10.) is None


def test_parallel_image_processing_matches_sequential_and_keeps_order():
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from eno_calibration.adapters.simulation.physics_worker import PhysicalCapture
    c=PhysicalCapture.__new__(PhysicalCapture)
    image=np.full((600,800,3),255,np.uint8)
    for row in range(9):
        for col in range(12):
            if (row+col)%2==0:image[30+row*60:30+(row+1)*60,40+col*60:40+(col+1)*60]=0
    u,v=np.meshgrid(np.arange(800,dtype=np.float32),np.arange(600,dtype=np.float32))
    items=[(str(i),image.copy()) for i in range(4)]
    c.rectifiers={name: SimpleNamespace(maps=(u,v)) for name, _ in items}
    reference=[c.process_camera(x) for x in items]
    original=cv2.getNumThreads()
    try:
        cv2.setNumThreads(2)
        with ThreadPoolExecutor(max_workers=4) as pool:parallel=list(pool.map(c.process_camera,items))
    finally:cv2.setNumThreads(original)
    for a,b in zip(reference,parallel):
        assert a[0]==b[0] and a[2]['accepted']
        np.testing.assert_array_equal(a[1],b[1])
        assert a[2]==b[2]


@pytest.mark.parametrize('persistent',[False,True])
def test_visual_rejection_retries_without_resetting_anchor(tmp_path,monkeypatch,persistent):
    import copy,threading
    from types import SimpleNamespace
    from eno_calibration.adapters.simulation import physics_worker as worker
    K,good=record();bad=record(.004)[1]
    c=worker.PhysicalCapture.__new__(worker.PhysicalCapture)
    c.folder=tmp_path;c.rejected_count=0;c.nominal=dict(chain=[])
    c.visual_station=VisualStation(['left','right'],K);c.visual_station.check(good)
    c.motion=SimpleNamespace(check=lambda:dict(source_time_ns=1_800_000_001_000_000_000,pose=[0.,0.,0.],source_domain=dict(clock_id='device',odom_epoch=0,odom_frame='odom',base_frame='base_link')),stationary=lambda:(0,1),lock=threading.RLock(),history=[])
    c.check=lambda:None;c.progress=lambda *a:None;c.publisher=SimpleNamespace(publish=lambda *a:None)
    c.observations=dict(complete=False,frames=[]);row=dict(id='sample',board_id=0,split='train',q_rad=[]);c.plan=[row]
    clock=[0.]
    def now():clock[0]+=10.;return clock[0]
    monkeypatch.setattr(worker.time,'monotonic',now)
    calls=[0]
    def images(_, *, native=False):
        assert native
        calls[0]+=1
        current=bad if persistent or calls[0]==1 else good
        return copy.deepcopy(current),{n:np.zeros((8,8,3),np.uint8) for n in ('left','right')},dict(sequence=calls[0],simulation_time_s=2.,source_time_s=1_800_000_002.,joint_exposure=dict(positions_rad={}))
    c.images=images
    if persistent:
        with pytest.raises(TimeoutError):c.capture(row,np.zeros(3))
        assert not c.observations['frames']
    else:
        c.capture(row,np.zeros(3));assert len(c.observations['frames'])==1 and calls[0]==2
    assert c.rejected_count>0
    assert not (tmp_path/'rejected').exists()
    assert len(list((tmp_path/'images').glob('*/*.png')))==(0 if persistent else 2)
    with pytest.raises(RuntimeError,match='视觉漂移'):c.visual_station.check(bad)
