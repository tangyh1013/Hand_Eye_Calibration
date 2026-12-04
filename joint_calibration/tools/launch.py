#!/usr/bin/env python3
"""Launch the migrated application with explicit sibling dependencies."""
import importlib.util
import os
from pathlib import Path
import sys
import subprocess
ROOT=Path(__file__).resolve().parents[1]

def main():
    mode=sys.argv[1]
    core=Path(os.environ.get('ENO_NAVIGATION_ROOT',ROOT.parent.parent/'eno-navigation-cpp')).expanduser().resolve()
    if not (core/'adapters/web/eno_web/network.py').is_file():
        raise SystemExit(f'缺少同级 eno-navigation-cpp 工程: {core}；可用 ENO_NAVIGATION_ROOT 指定。')
    path=core/'adapters/sdkpy/resolve_sdk.py'
    spec=importlib.util.spec_from_file_location('calibration_sdk_resolver',path)
    resolver=importlib.util.module_from_spec(spec);spec.loader.exec_module(resolver)
    sdk=resolver.resolve(core,os.environ.get('SDK_ROOT',str(ROOT.parent.parent/'stark_sdk_py')),check_only=True)
    candidates=([Path(os.environ['SDK_PYTHON'])] if os.environ.get('SDK_PYTHON') else
                [sdk/'.venv/bin/python',core/'.venv/bin/python',ROOT/'.venv/bin/python',Path(sys.executable)])
    python=next((p for p in candidates if p.is_file() and os.access(p,os.X_OK)),None)
    if python is None:raise SystemExit('未找到已配置的 Python 环境。')
    version=subprocess.check_output([str(python),'-I','-c','import sys; print("%d.%d" % sys.version_info[:2])'],text=True,timeout=5).strip()
    if version!='3.11':
        raise SystemExit(f'当前Python为{version}，SDK要求3.11。请先在 {sdk} 按README运行 scripts/install.sh；启动不会自动安装或切入容器。')
    opencv=subprocess.check_output([str(python),'-I','-c',
        'import cv2; print(cv2.__version__)'],text=True,timeout=5).strip()
    if opencv.split('.',1)[0]!='5':
        raise SystemExit(f'标定需要 OpenCV 5.x，当前版本为 {opencv}。'
                         '请用 SDK_PYTHON 指定安装了 OpenCV 5.x 的 Python 3.11 环境。')
    print(f'Calibration Python: {python} (OpenCV {opencv})',flush=True)
    env=dict(os.environ,SDK_ROOT=str(sdk),ENO_NAVIGATION_ROOT=str(core),ENO_CALIBRATION_ROOT=str(ROOT),OPENBLAS_NUM_THREADS='1')
    env['PYTHONPATH']=os.pathsep.join([str(ROOT/'src'),str(ROOT.parent),str(core/'src/localization/python'),str(core/'src/runtime/python'),str(sdk/'src'),str(core/'adapters/web'),str(core/'adapters/mujoco'),str(core/'adapters/sdkpy'),str(sdk),env.get('PYTHONPATH','')])
    if mode=='simulation':env['MUJOCO_GL']='egl'
    os.execve(str(python),[str(python),str(ROOT/'tools/entry.py'),mode,*sys.argv[2:]],env)
if __name__=='__main__':main()
