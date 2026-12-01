"""Test the migrated package against explicit sibling dependencies."""
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
NAV=Path(os.environ.get('ENO_NAVIGATION_ROOT',ROOT.parent.parent/'eno-navigation-cpp')).resolve()
SDK=Path(os.environ.get('SDK_ROOT',ROOT.parent.parent/'stark_sdk_py')).resolve()
os.environ['SDK_ROOT']=str(SDK)
os.environ['ENO_NAVIGATION_ROOT']=str(NAV)
os.environ.setdefault('MUJOCO_GL','egl')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
paths=[ROOT/'src',NAV/'src/localization/python',NAV/'src/runtime/python',
       SDK/'src',NAV/'adapters/web',NAV/'adapters/mujoco',NAV/'adapters/sdkpy',SDK]
sys.path[:0]=[str(p) for p in paths]
os.environ['PYTHONPATH']=os.pathsep.join(str(p) for p in paths)
