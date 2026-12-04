"""MuJoCo owns scene assets and worker construction; workflow sees only ports."""
import json
from pathlib import Path
import sys
from ...contracts import CaptureSpec
from ...jobs import ProcessJob
from ...geometry import camera_order


class SimulationBackend:
    def __init__(self, assets, group, config, plan, *, front_intrinsics=None):
        self.assets = Path(assets)/group
        self.root = Path(assets).resolve().parents[1]
        self.config = dict(config)
        self.physics = json.loads((self.root/'configs/simulation.json').read_text())
        self.plan = list(plan)
        self.front_intrinsics = Path(front_intrinsics).resolve(strict=True) if front_intrinsics else None
        nominal = json.loads((self.assets/'checkerboard/dataset/nominal.json').read_text())
        self.spec = CaptureSpec(group, tuple(camera_order(nominal)), len(plan), True)
        if not plan or len({x['id'] for x in plan}) != len(plan):
            raise ValueError('Empty plan or duplicate sample IDs')

    def _scene(self, directory, preview):
        from .generated_scene import generate
        return generate(self.root,self.spec.group,
                        directory/('preview_scene' if preview else 'capture_scene'),
                        self.plan,face_size=self.config['preview_face_size'] if preview else 2048,
                        front_intrinsics=self.front_intrinsics)

    def _start(self, directory, publish, preview):
        scene = self._scene(directory, preview)
        options = directory/'preview_options.json'
        options.write_text(json.dumps(self.config))
        command = [sys.executable, '-m', 'eno_calibration.adapters.simulation.worker',
                   '--scene', str(scene), '--publish', str(publish), '--config', str(options)]
        if preview:
            command.append('--preview')
        job = ProcessJob(command, directory/('preview.log' if preview else 'capture.log'))
        return job, scene/'checkerboard/dataset'

    def preview(self, directory, publish):
        return self._start(directory, publish, True)[0]

    def capture(self, directory, publish):
        from ..sdkpy.backend import HardwareJob
        dataset = directory/'dataset'
        plan = directory/'physical_plan.json'
        plan.write_text(json.dumps(self.plan))
        command = [sys.executable, '-m', 'eno_calibration.adapters.simulation.physics_worker',
                   '--root', str(self.root), '--group', self.spec.group,
                   '--dataset', str(dataset), '--publish', str(publish),
                   '--physics-dt', str(self.physics['physics_dt_s'])]
        if self.physics['fast_motion']:command.append('--experimental-fast')
        if self.front_intrinsics is not None:
            command += ['--front-intrinsics', str(self.front_intrinsics)]
        command += ['--plan', str(plan)]
        return HardwareJob(command, directory/'capture.log', dataset/'shutdown.json'), dataset
