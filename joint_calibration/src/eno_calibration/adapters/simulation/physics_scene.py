"""Overview of measured MuJoCo state, read-only; never interpolates or drives physics."""
import argparse,fcntl,json,signal,time
from pathlib import Path
import mujoco,numpy as np
from .scene_view import SceneView

def main():
    p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);a=p.parse_args();folder=a.directory
    fixture=json.loads((folder/'fixture.json').read_text());nom=json.loads((folder/'nominal.json').read_text())
    model=mujoco.MjModel.from_binary_path(str(folder/'camera/model.mjb'));model.vis.global_.offwidth=max(960,model.vis.global_.offwidth);model.vis.global_.offheight=max(540,model.vis.global_.offheight)
    data=mujoco.MjData(model);n=model.nq;m=model.nmocap;state=np.memmap(folder/'camera/state.bin',dtype='float64',mode='r',shape=(1+n+7*m,));fd=open(folder/'camera/state.bin','rb')
    view=SceneView(model,data,model.body('chassis_base').id,[model.joint(j['name']).qposadr[0] for j in nom['chain']],np.array(fixture['world_from_board']),Path(fixture['publish']),[np.array(t) for t in fixture['station_roots']],physical=True)
    stop=False
    def cancel(*_):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGTERM,cancel);signal.signal(signal.SIGINT,cancel)
    last=-1
    try:
        while not stop:
            fcntl.flock(fd,fcntl.LOCK_SH);snapshot=state.copy();fcntl.flock(fd,fcntl.LOCK_UN)
            if snapshot[0]>=0 and snapshot[0]!=last:
                last=float(snapshot[0]);data.qpos[:]=snapshot[1:1+n];data.mocap_pos[:]=snapshot[1+n:1+n+3*m].reshape(m,3);data.mocap_quat[:]=snapshot[1+n+3*m:].reshape(m,4);mujoco.mj_forward(model,data)
                try:progress=json.loads((folder/'progress.json').read_text())
                except (FileNotFoundError,json.JSONDecodeError):progress=dict(phase='准备物理仿真',id='initial',board_id=0,captured=0,total=96)
                view.publish(progress['phase'],progress,progress['captured'],progress['total'])
            time.sleep(.1)
    finally:view.close();state._mmap.close();fd.close()

if __name__=='__main__':main()
