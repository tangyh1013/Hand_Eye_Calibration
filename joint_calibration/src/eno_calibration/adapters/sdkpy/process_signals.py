"""Reassert the worker's cancellation handlers after native camera initialization."""
from contextlib import contextmanager
import signal


@contextmanager
def camera_cancellation(cancel):
    # libstk_cam installs native handlers while opening cameras. Python's cached
    # getsignal() value cannot prove that the OS disposition still points to it.
    previous={sig:signal.signal(sig,cancel) for sig in (signal.SIGTERM,signal.SIGINT)}
    try:
        yield
    finally:
        for sig,handler in previous.items():signal.signal(sig,handler)
