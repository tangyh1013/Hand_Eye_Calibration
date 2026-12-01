"""Bounded subprocess lifecycle, shared by backend workers and solver."""
import os
from pathlib import Path
import signal
import subprocess
import sys


class ProcessJob:
    def __init__(self, command, log):
        with Path(log).open('wb') as stream:
            self.process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                            start_new_session=True)

    def poll(self):
        return self.process.poll()

    def stop(self):
        if self.poll() is not None:
            return
        try:
            os.killpg(self.process.pid, signal.SIGTERM)
        except ProcessLookupError:
            self.process.wait()
            return
        try:
            self.process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.process.wait(timeout=3)


class SolverProcess:
    def start(self, dataset, output, log):
        return ProcessJob([sys.executable, '-m', 'eno_calibration.solver',
                           '--dataset', str(dataset), '--output', str(output)], log)
