import json
import socket
import struct
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from urllib.request import urlopen
import cv2
import numpy as np
import pytest
from eno_calibration.live_preview import LivePreview,push,address,MAX_MESSAGE
from eno_calibration.storage import save_images,write_json
from eno_calibration.retention import finish_session


def test_cross_process_push_latest_clear_and_no_preview_files(tmp_path):
    receiver=LivePreview(tmp_path,('left','right'));receiver.start()
    try:
        script="from eno_calibration.live_preview import push; import sys; assert push(sys.argv[1],'frame',{'sequence':1},{'left':b'jpeg-one'})"
        subprocess.run([sys.executable,'-c',script,str(tmp_path)],check=True)
        assert receiver.frame()['sequence']==1
        stamp,image=receiver.image('left');assert image==b'jpeg-one'
        assert push(tmp_path,'frame',{'sequence':2},{'left':b'newest'})
        assert receiver.wait_image('left',stamp,.1)[1]==b'newest'
        assert not list(tmp_path.iterdir())
        receiver.clear();assert receiver.frame()=={} and receiver.image('left') is None
        assert push(tmp_path,'motion',{'phase':'waiting'})
        assert receiver.metadata('motion')['phase']=='waiting'
        assert not push(tmp_path,'frame',{}, {'unknown':b'x'})
        assert receiver.image('unknown') is None
    finally:receiver.close()
    assert not receiver.thread.is_alive()
    assert not push(tmp_path,'frame',{}, {'left':b'x'})


def test_bad_or_stalled_connection_does_not_poison_next_frame(tmp_path):
    receiver=LivePreview(tmp_path,('left',));receiver.start()
    try:
        with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as sock:
            sock.connect(address(tmp_path));sock.sendall(struct.pack('!I',MAX_MESSAGE+1))
        with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as sock:
            sock.connect(address(tmp_path));sock.sendall(struct.pack('!I',100));time.sleep(.25)
        assert push(tmp_path,'frame',{'sequence':3},{'left':b'valid'})
        assert receiver.image('left')[1]==b'valid'
        ended=[]
        t=threading.Thread(target=lambda:ended.append(receiver.wait_image('right',None,10)));t.start()
        receiver.close();t.join(1);assert not t.is_alive() and ended==[None]
    finally:receiver.close()


def test_mjpeg_stream_reads_cache_directly(tmp_path):
    from http.server import ThreadingHTTPServer
    from eno_calibration.adapters.web.server import handler
    cache=LivePreview(tmp_path,('left',));pixels=np.full((12,16,3),127,np.uint8)
    ok,jpeg=cv2.imencode('.jpg',pixels);assert ok
    cache.update('frame',{}, {'left':jpeg.tobytes()})
    session=SimpleNamespace(names=['left','right','head_left','head_right'],spec=SimpleNamespace(simulation_only=False),
                            state='preview',wait_image=cache.wait_image)
    closing=threading.Event();server=ThreadingHTTPServer(('127.0.0.1',0),handler(session,'token',closing));server.daemon_threads=True
    thread=threading.Thread(target=server.serve_forever);thread.start()
    try:
        with urlopen(f'http://127.0.0.1:{server.server_port}/video.mjpg?camera=left',timeout=2) as response:
            assert response.readline()==b'--frame\r\n'
            assert response.readline()==b'Content-Type: image/jpeg\r\n'
            size=int(response.readline().split(b':')[1]);assert response.readline()==b'\r\n'
            assert response.read(size)==jpeg.tobytes()
            session.state='error'
            assert response.readline()==b'\r\n'
            assert response.readline()==b'--frame--\r\n'
        assert not list(tmp_path.iterdir())
    finally:
        closing.set();cache.close();server.shutdown();thread.join(2);server.server_close()


def test_only_accepted_sample_png_survives_cleanup(tmp_path):
    pixels=np.arange(18*12*3,dtype=np.uint8).reshape(12,18,3)
    save_images(tmp_path/'dataset','sample',{'left':pixels})
    save_images(tmp_path/'dataset','unaccepted',{'left':pixels})
    write_json(tmp_path/'dataset/images/sample/feedback.json',{'unused':True})
    write_json(tmp_path/'dataset/observations.json',{'frames':[{'id':'sample','cameras':{'left':{}}}]})
    finish_session(tmp_path, state="complete")
    np.testing.assert_array_equal(cv2.imread(str(tmp_path/'dataset/images/sample/left.png')),pixels)
    assert not (tmp_path/'dataset/images/sample/feedback.json').exists()
    assert not (tmp_path/'dataset/images/unaccepted').exists()


def test_publisher_encodes_and_pushes_four_views_without_files(tmp_path):
    from pathlib import Path
    from eno_calibration.preview import Publisher
    config=json.loads((Path(__file__).resolve().parents[1]/'configs/web.json').read_text())
    names=('chassis_left','chassis_right','head_left','head_right')
    receiver=LivePreview(tmp_path,names);receiver.start()
    try:
        publisher=Publisher(tmp_path,config,True)
        images={name:np.zeros((24,32,3),np.uint8) for name in names}
        record={'id':'live','cameras':{name:{'accepted':False} for name in names}}
        publisher.publish(record,images,0,96)
        frame=receiver.frame()
        assert frame['sequence']==1 and frame['preview'] and not frame['placement_ready']
        for name in names:
            jpeg=receiver.image(name)[1]
            assert cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_COLOR).shape==(24,32,3)
        assert not list(tmp_path.iterdir())
    finally:receiver.close()


def test_alignment_precheck_requires_consecutive_passing_previews(monkeypatch, tmp_path):
    from eno_calibration import preview

    monkeypatch.setattr(preview, 'board_status', lambda *args: (dict(detected=True, in_guide=False), None))
    frames = []
    monkeypatch.setattr(preview, 'push', lambda _, topic, metadata, images: frames.append(metadata))
    config = dict(guide_bounds=[0, 0, 1, 1], alignment_before_capture=True,
                  separate_live_video=True, stable_frames=3)
    publisher = preview.Publisher(tmp_path, config, True)
    passed = iter([True, True, False, True, True, True])
    publisher.start_check = lambda _: dict(passed=next(passed), reason='底盘双目板位姿不一致')
    names = ('chassis_left', 'chassis_right', 'head_left', 'head_right')
    images = {n: np.zeros((24,32,3), dtype=np.uint8) for n in names}
    record = dict(id='live', cameras={n: dict(accepted=True) for n in names})
    for _ in range(6):
        publisher.publish(record, images, 0, 96)
    assert [f['placement_ready'] for f in frames] == [False, False, False, False, False, True]
    assert frames[2]['stable_frames'] == 0
    assert not frames[2]['alignment_check']['passed']
