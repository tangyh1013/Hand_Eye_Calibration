"""Apply the recorded front optical profile to the matching simulation eyes."""
import json

import numpy as np

from ...geometry import camera_order


MEI_FIELDS = ('fx', 'fy', 'cx', 'cy', 'xi', 'k1', 'k2', 'p1', 'p2')


def render_intrinsics(root, names, render_config, source=None):
    if source is None:
        shared = render_config['cameras']['chassis_left']['intrinsics']
        return {name: dict(shared) for name in names}

    front = json.loads((root/'configs/front/nominal.json').read_text())
    record = json.loads(source.read_text())
    result = {}
    for name, source_name in zip(names, camera_order(front), strict=True):
        physical = record['camera_ids'][source_name]
        intr = record['captured'][physical]['intrinsics']
        size = (render_config['calibration_width'], render_config['calibration_height'])
        if (intr['width'], intr['height']) != size:
            raise ValueError(f'{source_name}: recorded sensor resolution differs from the renderer')
        if any(abs(intr.get(key, 0.)) > 1e-12 for key in ('k3', 'k5', 'k6')):
            raise ValueError(f'{source_name}: unsupported Mei distortion terms')
        lens = {key: float(intr[key]) for key in MEI_FIELDS}
        if not np.isfinite(list(lens.values())).all() or min(lens['fx'], lens['fy']) <= 0 or lens['xi'] < 0:
            raise ValueError(f'{source_name}: invalid Mei intrinsics')
        result[name] = lens
    return result


def detector_intrinsics(template, lens):
    return dict(template,
                K=[[lens['fx'], 0., lens['cx']], [0., lens['fy'], lens['cy']], [0., 0., 1.]],
                D=[lens[k] for k in ('k1', 'k2', 'p1', 'p2')], xi=lens['xi'])
