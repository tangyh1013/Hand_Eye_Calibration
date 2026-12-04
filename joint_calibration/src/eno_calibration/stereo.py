"""Estimate each rigid stereo transform from checkerboard views at the same stationary pose."""
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from .checkerboard import native_corners
from .geometry import make_transform
from .rectification import mei_project


def _board_seed(obj, pixels, K):
    ok, r, t = cv2.solvePnP(obj, pixels, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or t[2, 0] <= 0:
        raise ValueError('Stereo view has no positive-depth board pose')
    return np.r_[r.ravel(), t.ravel()]


def _board_points(pose, obj):
    return Rotation.from_rotvec(pose[:3]).apply(obj) + pose[3:]


def _pinhole(xyz, K):
    return xyz[..., :2] / np.maximum(xyz[..., 2:], .01) * K.diagonal()[:2] + K[:2, 2]


def _rms(delta):
    return float(np.sqrt(np.mean(np.sum(delta**2, axis=-1))))


def fit_stereo_pair(frames, names, K, native_intrinsics=None):
    """Fit one free left-from-right transform and independent training board poses."""
    views = {'train': [], 'validation': []}
    layout = None
    for frame in frames:
        a, b = (frame['cameras'][name] for name in names)
        if not (a['accepted'] and b['accepted']):
            continue
        obj = np.asarray(a['object_points'], dtype=float)
        if not np.array_equal(obj, b['object_points']) or len(obj) < 6:
            continue
        if layout is None:
            layout = obj
        if not np.array_equal(obj, layout):
            continue
        rect = np.asarray([c['pixels'] for c in (a, b)], dtype=float)
        native = np.asarray([c['native_pixels'] for c in (a, b)], dtype=float) if all(
            'native_pixels' in c for c in (a, b)
        ) else None
        views[frame['split']].append((rect, native))
    train, validation = views['train'], views['validation']
    if len(train) < 3 or not validation:
        raise ValueError('Stereo fit requires at least three training views and a held-out view')
    use_native = native_intrinsics is not None and all(v[1] is not None for v in train)
    domain = int(use_native)

    def project(xyz, eye):
        if use_native:
            cfg = native_intrinsics[names[eye]]
            return mei_project(xyz, np.asarray(cfg['K']), cfg['D'], cfg['xi'])
        return _pinhole(xyz, K)

    # Rectified PnP is an initializer even when optimizing raw pixels.
    left_seed = np.array([_board_seed(layout, v[0][0], K) for v in train])
    right_seed = np.array([_board_seed(layout, v[0][1], K) for v in train])
    Rl, Rr = Rotation.from_rotvec(left_seed[:, :3]), Rotation.from_rotvec(right_seed[:, :3])
    seed_rotations = Rl * Rr.inv()
    seed_centers = left_seed[:, 3:] - seed_rotations.apply(right_seed[:, 3:])
    initial = np.r_[seed_rotations.mean().as_rotvec(), np.median(seed_centers, axis=0), left_seed.ravel()]
    target = np.stack([v[domain] for v in train])
    rows_per_view = 4*len(layout)
    sparsity = lil_matrix((len(train)*rows_per_view, len(initial)), dtype=bool)
    sparsity[:, :6] = True
    for i in range(len(train)):
        sparsity[i*rows_per_view:(i+1)*rows_per_view, 6+6*i:12+6*i] = True

    def predict(p):
        R = Rotation.from_rotvec(p[:3]).as_matrix()
        poses = p[6:].reshape(-1, 6)
        boards = Rotation.from_rotvec(poses[:, :3]).as_matrix()
        left = np.einsum('vij,kj->vki', boards, layout) + poses[:, None, 3:]
        return left, (left-p[3:6]) @ R

    def residual(p):
        xyz = predict(p)
        pixels = np.stack([project(points, eye) for eye, points in enumerate(xyz)], axis=1)
        return (pixels-target).ravel()

    fit = least_squares(residual, initial, jac_sparsity=sparsity.tocsr(), loss='soft_l1',
                        f_scale=1., x_scale=np.r_[[.03]*6, np.tile([.15]*6, len(train))],
                        tr_options={'atol': 1e-9, 'btol': 1e-9}, max_nfev=80,
                        ftol=1e-9, xtol=1e-9, gtol=1e-8)
    if not fit.success or min(points[..., 2].min() for points in predict(fit.x)) <= 0:
        raise ValueError('Stereo fit failed to converge with positive depths')
    R = Rotation.from_rotvec(fit.x[:3]).as_matrix()
    t = fit.x[3:6]
    # Marginalize each nuisance board pose to check stereo observability.
    info = np.zeros((6, 6))
    for i in range(len(train)):
        rows = fit.jac[i*rows_per_view:(i+1)*rows_per_view]
        a = rows[:, :6].toarray()
        b = rows[:, 6+6*i:12+6*i].toarray()
        effective = a-b@np.linalg.lstsq(b, a, rcond=None)[0]
        info += effective.T@effective
    eigenvalues = np.linalg.eigvalsh(info)
    if eigenvalues[0] <= 1e-8 * eigenvalues[-1]:
        raise ValueError('Stereo transform is not observable in the training views')

    # Estimate board pose using one eye of each held-out pair and score the other.
    def cross_projection(rect, observed, eye):
        seed = _board_seed(layout, rect[eye], K)
        if use_native:
            pose = least_squares(
                lambda p: (project(_board_points(p, layout), eye)-observed[eye]).ravel(),
                seed, method='lm', max_nfev=50,
            )
            if not pose.success:
                raise ValueError('Held-out monocular board pose did not converge')
            seed = pose.x
        xyz = _board_points(seed, layout)
        other = (xyz-t) @ R if eye == 0 else xyz @ R.T+t
        if min(xyz[:, 2].min(), other[:, 2].min()) <= 0:
            raise ValueError('Held-out stereo projection has negative depth')
        return project(other, 1-eye)-observed[1-eye]

    cross = []
    failed = []
    for rect, native in validation:
        observed = native if use_native else rect
        if observed is None:
            failed.append('Missing native measurement')
            continue
        try:
            cross.append([cross_projection(rect, observed, eye) for eye in (0, 1)])
        except (ValueError, cv2.error) as exc:
            failed.append(str(exc))
    residuals = np.asarray(cross)

    return dict(left=names[0], right=names[1], left_from_right=make_transform(R, t).tolist(),
                baseline_mm=float(np.linalg.norm(t)*1000),
                pixel_domain='native_mei' if use_native else 'rectified_pinhole',
                train=dict(pairs=len(train), rms_px=_rms(fit.fun.reshape(-1, 2))),
                validation=dict(pairs=len(cross), expected_pairs=len(validation), failures=failed,
                                rms_px=_rms(residuals) if cross else None,
                                left_to_right_rms_px=_rms(residuals[:, 0]) if cross else None,
                                right_to_left_rms_px=_rms(residuals[:, 1]) if cross else None))


def fit_stereo_rigs(dataset, problem):
    """Use stored measurements, or redetect archived raw images from older runs."""
    intrinsics = problem.nominal.get('native_intrinsics', {})
    hardware = dataset/'hardware.json'
    if not intrinsics and hardware.is_file():
        intrinsics = json.loads(hardware.read_text()).get('intrinsics', {})
    frames = [dict(f, cameras={n: dict(v) for n, v in f['cameras'].items()}) for f in problem.frames]

    def redetect(item):
        name, view, path = item
        raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if raw is not None:
            found = native_corners(raw, np.asarray(view['pixels']), problem.K, intrinsics[name])
            if found is not None:
                view['native_pixels'] = found.tolist()

    archived = []
    for frame in frames:
        for name, view in frame['cameras'].items():
            if not view['accepted'] or 'native_pixels' in view or intrinsics.get(name, {}).get('model') != 'mei':
                continue
            path = dataset/'raw/images'/frame['id']/(name+'.png')
            if path.is_file():
                archived.append((name, view, path))
    if archived:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(redetect, archived))

    pairs = {}
    for start, label in ((0, 'chassis'), (2, 'head')):
        names = tuple(problem.cameras[start:start+2])
        native = intrinsics if all(intrinsics.get(n, {}).get('model') == 'mei' for n in names) else None
        try:
            result = fit_stereo_pair(frames, names, problem.K, native)
        except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
            result = dict(left=names[0], right=names[1], error=str(exc))
        # Fix a rig only when its independent training data supports the rigid model.
        result['constrain_joint_fit'] = 'train' in result and result['train']['rms_px'] < 1.
        pairs[label] = result
    return pairs
