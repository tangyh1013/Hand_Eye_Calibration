"""Read-only fallback when the installed SDK cannot supply motion dependencies."""
import json
from pathlib import Path
import sys
from ...contracts import CaptureSpec
from ...jobs import ProcessJob, SolverProcess
from ...workflow import Session
from ..web.server import serve as serve_web
from ...paths import output_root


class PreviewBackend:
    def __init__(self,root,group):
        self.root=Path(root)
        config=json.loads((self.root/'configs'/group/'hardware.json').read_text())
        self.spec=CaptureSpec(group,tuple(config['camera_ids']),0,False)

    def preview(self,directory,publish):
        return ProcessJob([sys.executable,'-m','eno_calibration.adapters.sdkpy.preview_worker',
                           '--root',str(self.root),'--group',self.spec.group,'--publish',str(publish)],directory/'preview.log')

    def capture(self,*_):
        raise RuntimeError('Hardware calibration is not commissioned')


class PreviewSession(Session):
    def snapshot(self):
        state=super().snapshot()
        state['ready']=False
        state['calibration_blocker']='真机预览：SDK 运动依赖检查未通过，当前不能开始标定。具体缺项见终端。'
        return state


def serve(root,group,*,host=None,port=None,sessions=None):
    root=Path(root)
    config=json.loads((root/'configs/web.json').read_text())
    session=PreviewSession(PreviewBackend(root,group),SolverProcess(),config,
                           root=sessions or output_root()/'hardware_preview',output=output_root()/'config')
    serve_web(session,config,host=host,port=port)
