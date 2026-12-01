"""Hardware binding for the same four-camera workflow used in simulation."""
import json
from pathlib import Path
import subprocess
import sys
from ...contracts import CaptureSpec
from ...geometry import camera_order
from ...jobs import ProcessJob


class HardwareJob(ProcessJob):
    """Signal the owner only: a process-group TERM would also kill the SDK bridge."""
    def __init__(self,command,log,receipt):
        super().__init__(command,log);self.receipt=receipt

    def stop(self):
        if self.poll() is None:
            self.process.terminate()
            try:self.process.wait(timeout=12)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError('真机控制进程未确认停止，请检查设备；没有强杀 DDS 桥接进程') from exc
        if not self.receipt.exists() or not json.loads(self.receipt.read_text()).get('closed'):
            raise RuntimeError('未收到 SDK 停止/关闭回执；不能报告正常停止')


class HardwareBackend:
    def __init__(self,root,group,config,plan):
        self.root=Path(root);self.group=group;self.plan=plan
        nominal=json.loads((self.root/'configs'/group/'nominal.json').read_text())
        hardware=json.loads((self.root/'configs'/group/'hardware.json').read_text())
        if len(set(hardware['camera_ids'].values()))!=4 or None in hardware['camera_ids'].values():
            raise ValueError('当前相机组的四路物理通道未完整绑定')
        if not plan or len({r['id'] for r in plan})!=len(plan):raise ValueError('Invalid capture plan')
        self.spec=CaptureSpec(group,tuple(camera_order(nominal)),len(plan),False,
            bool(hardware.get('initial_alignment',{}).get('enabled',False)))

    def preview(self,directory,publish):
        from .manual_preview import ManualPreview
        return ManualPreview([sys.executable,'-m','eno_calibration.adapters.sdkpy.preview_worker',
            '--root',str(self.root),'--group',self.group,'--publish',str(publish)],directory/'preview.log',directory)

    def capture(self,directory,publish):
        dataset=directory/'dataset'
        return HardwareJob([sys.executable,'-m','eno_calibration.adapters.sdkpy.capture_worker',
            '--root',str(self.root),'--group',self.group,'--publish',str(publish),'--dataset',str(dataset)],
            directory/'capture.log',dataset/'shutdown.json'),dataset
