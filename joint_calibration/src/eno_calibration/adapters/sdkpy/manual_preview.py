"""Camera preview owns an optional existing SDK manual application until handoff."""
import json
from pathlib import Path
import sys
import time
from ...jobs import ProcessJob
from ...storage import write_json
from .backend import HardwareJob
from .motion import source_config


class ManualPreview(HardwareJob):
    def __init__(self,command,log,directory):
        self.directory=Path(directory)
        self.dataset=self.directory/'dataset'
        self.start_file=self.directory/'start_capture.json'
        self.capture_requested=False
        self.manual=None;self.panel=None;self.retiring=False
        super().__init__(command,log,self.dataset/'shutdown.json')

    def enable_manual(self):
        if self.retiring:raise ValueError('遥控正在退出')
        if self.manual is not None:return
        from .backend import HardwareJob
        output=self.directory/'manual'
        self.manual=HardwareJob([sys.executable,'-m','eno_calibration.adapters.sdkpy.manual_worker',
            '--sdk-config',str(source_config()),'--output',str(output),'--no-panel'],
            self.directory/'manual.log',output/'shutdown.json')

    def manual_status(self):
        result=dict(available=not self.retiring,enabled=self.manual is not None,ready=False)
        if self.manual is None:return result
        if self.manual.poll() is not None:
            return dict(result,error='遥控进程已退出；请查看 manual.log，重新启动 demo')
        output=self.directory/'manual'
        try:
            state=json.loads((output/'status.json').read_text())
            if self.panel is None:
                from eno_web.panel import Panel
                self.panel=Panel(output)
                self.panel.limits={**self.panel.limits,
                    "max_speed_m_s":min(.15,self.panel.limits["max_speed_m_s"]),
                    "max_yaw_rate_rad_s":min(.3,self.panel.limits["max_yaw_rate_rad_s"])}
            result['ready']=time.monotonic()-state.get('updated',0)<.5 and not state.get('task',{}).get('closed',False)
        except (OSError,ValueError,KeyError):pass
        return result

    def manual_command(self,message):
        if self.retiring:raise ValueError('遥控正在退出')
        if message.get('kind') not in ('manual','stop'):raise ValueError('这里只接受键盘遥控和停止')
        if not self.manual_status()['ready']:raise ValueError('遥控未就绪，请先启用并等待连接')
        if message['kind']=='manual':
            message={**message,'forward':.15,'lateral':.15,'yaw':.3}
        return self.panel.command(message)

    def retire_manual(self):
        self.retiring=True
        if self.manual is not None:
            if self.panel is not None:self.panel.close()
            self.manual.stop()  # HardwareJob requires confirmed SDK shutdown.
            self.manual=None;self.panel=None

    def start_capture(self):
        if not self.retiring or self.manual is not None or self.capture_requested:
            raise RuntimeError('准备正式采集前须确认遥控已关闭')
        if self.poll() is not None:
            raise RuntimeError('相机进程在切换到采集前退出')
        self.capture_requested=True
        write_json(self.start_file, dict(after_monotonic_ns=time.monotonic_ns()))
        return self.dataset

    def stop(self):
        try:
            self.retire_manual()
        finally:
            if self.capture_requested:
                super().stop()
            else:
                ProcessJob.stop(self)  # Before the start signal this worker owns only cameras.
