"""Native initialization can replace sigaction without updating Python's cache."""
import subprocess
import sys


def test_cancel_after_native_handler_replacement():
    code = """
import ctypes, signal
from eno_calibration.adapters.sdkpy.process_signals import camera_cancellation
received=[]
def cancel(signum,frame):received.append(signum)
signal.signal(signal.SIGTERM,cancel)
lib=ctypes.CDLL(None)
lib.signal.argtypes=[ctypes.c_int,ctypes.c_void_p]
lib.signal.restype=ctypes.c_void_p
lib.signal(signal.SIGTERM,ctypes.c_void_p(1))  # Native SIG_IGN.
assert signal.getsignal(signal.SIGTERM) is cancel
signal.raise_signal(signal.SIGTERM)
assert not received
with camera_cancellation(cancel):
    signal.raise_signal(signal.SIGTERM)
assert received==[signal.SIGTERM]
"""
    subprocess.run([sys.executable,'-c',code],check=True,timeout=10)
