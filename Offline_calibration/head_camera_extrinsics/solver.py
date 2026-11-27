"""Solve X_eye C_i = G_i Y, with fixed K/D/xi and one rigid board mount.

X_eye = T_body_face_camera, G_i = T_body_face_r_wrist,
Y = T_r_wrist_board, C_i = T_camera_board. Metres, radians.
Eye-to-hand convention: https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html
"""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from Offline_calibration.geometry import from_vector, inverse, mean_pose, pose_vector

EYES = ('head_forward_left', 'head_forward_right')


def corner_variants(pixels):
    grid = np.asarray(pixels).reshape(8, 11, 2)
    return np.array([grid, grid[::-1, ::-1], grid[::-1], grid[:, ::-1]]).reshape(4, 88, 2)


def grid_symmetries(points):
    """Four proper SE(3) transforms for the unmarked rectangle's index flips."""
    width, height = np.asarray(points).max(0)[:2]
    result = []
    for diagonal, translation in [([1,1,1],[0,0,0]), ([-1,-1,1],[width,height,0]),
                                  ([1,-1,-1],[0,height,0]), ([-1,1,-1],[width,0,0])]:
        T = np.diag([*diagonal, 1]).astype(float)
        T[:3,3] = translation
        result.append(T)
    return result


def center_initialization(rows, points):
    """Initialize camera and wrist-to-board centre without corner-order priors.

    R_X c_i + t_X - R_Gi y = t_Gi. First solve its linear relaxation,
    project R_X onto SO(3), then optimize these nine rigid/centre variables.
    Only fit rows may be passed; no simulation mount/camera pose is needed.
    """
    if len(rows) < 10 or any(r['use'] != 'fit' for r in rows):
        raise ValueError('Initialization requires at least 10 fitting observations')
    center = np.mean(points, axis=0)
    G = np.array([r['G'] for r in rows])
    C = np.array([r['C'] for r in rows])
    centers = C[:,:3,:3] @ center + C[:,:3,3]
    A = np.concatenate([np.c_[np.kron(c[None,:], np.eye(3)), np.eye(3), -g[:3,:3]]
                        for c,g in zip(centers,G)])
    values, _, rank, singular = np.linalg.lstsq(A, G[:,:3,3].ravel(), rcond=None)
    if rank < 15 or singular[-1]/singular[0] < 1e-6:
        raise ValueError('Insufficient independent robot motion for camera/mount estimation')
    u, _, vt = np.linalg.svd(values[:9].reshape(3,3,order='F'))
    R = u @ np.diag([1,1,np.linalg.det(u@vt)]) @ vt
    translation_center = np.linalg.lstsq(A[:,9:],
        (G[:,:3,3] - centers @ R.T).ravel(), rcond=None)[0]

    def residual(x):
        return (centers @ Rotation.from_rotvec(x[:3]).as_matrix().T + x[3:6]
                - G[:,:3,:3] @ x[6:] - G[:,:3,3]).ravel()

    start = np.r_[Rotation.from_matrix(R).as_rotvec(), translation_center]
    fit = least_squares(residual, start, x_scale='jac', max_nfev=200,
                        ftol=1e-11, xtol=1e-11, gtol=1e-11)
    if not fit.success:
        raise ValueError('Board-centre initialization failed')
    return from_vector(fit.x[:6]), fit.x[6:], {
        'linear_rank':int(rank), 'linear_singular_values':singular.tolist(),
        'center_initialization_rms_mm':float(np.sqrt(np.mean(fit.fun**2)*3)*1000)}


def predict(rows, camera, X, Y, points):
    G = np.array([r['G'] for r in rows])
    wrist_points = points @ Y[:3,:3].T + Y[:3,3]
    body_points = np.einsum('nij,kj->nki',G[:,:3,:3],wrist_points) + G[:,None,:3,3]
    optical = (body_points - X[:3,3]) @ X[:3,:3]
    if np.any(optical[:,:,2] <= 0):
        raise ValueError('Predicted target behind the camera')
    return camera.project_rays(optical)


def choose_order(observed, predicted):
    variants = corner_variants(observed)
    index = int(np.argmin(np.mean((variants-predicted)**2, axis=(1,2))))
    return variants[index], index


def fit_extrinsics(rows, cameras, points):
    """Fit 18 parameters using fit views only, then freeze them for validation."""
    train = [r for r in rows if r['use'] == 'fit']
    groups = {eye:[r for r in train if r['camera_id']==eye] for eye in EYES}
    initial = {eye:center_initialization(groups[eye],points) for eye in EYES}
    cameras0 = {eye:initial[eye][0] for eye in EYES}
    symmetries = grid_symmetries(points)
    mounts = [inverse(r['G']) @ cameras0[eye] @ r['C'] for eye in EYES for r in groups[eye]]
    reference = mounts[0]
    aligned = [min([M@S for S in symmetries],
                   key=lambda T:Rotation.from_matrix(reference[:3,:3].T@T[:3,:3]).magnitude())
               for M in mounts]
    Y0 = mean_pose(aligned)
    center0 = np.mean([v[1] for v in initial.values()],axis=0)
    Y0[:3,3] = center0 - Y0[:3,:3] @ points.mean(0)
    start = np.concatenate([pose_vector(cameras0[e]) for e in EYES]+[pose_vector(Y0)])

    def decode(x):
        return {e:from_vector(x[6*i:6*i+6]) for i,e in enumerate(EYES)}, from_vector(x[12:])

    last_orders = None
    for iteration in range(5):
        X,Y = decode(start)
        observations, orders = {}, []
        for eye in EYES:
            predictions = predict(groups[eye],cameras[eye],X[eye],Y,points)
            selected = [choose_order(r['pixels'],p) for r,p in zip(groups[eye],predictions)]
            observations[eye] = np.array([v[0] for v in selected])
            orders.extend(v[1] for v in selected)
        if orders == last_orders:
            break

        def residual(x):
            X,Y = decode(x)
            return np.concatenate([(predict(groups[e],cameras[e],X[e],Y,points)
                                    - observations[e]).ravel() for e in EYES])

        fit = least_squares(residual,start,x_scale='jac',max_nfev=180,
                            ftol=1e-10,xtol=1e-10,gtol=1e-8)
        if not fit.success or not np.isfinite(fit.x).all():
            raise ValueError('Joint fixed-intrinsics extrinsic refinement failed')
        start, last_orders = fit.x, orders
    else:
        raise ValueError('Checkerboard indexing did not stabilize')
    # Column-normalized rank check avoids comparing raw metre/radian scales.
    normalized_jacobian = fit.jac / np.linalg.norm(fit.jac,axis=0)
    singular = np.linalg.svd(normalized_jacobian,compute_uv=False)
    if singular[-1]/singular[0] < 1e-6:
        raise ValueError('Extrinsic camera/mount parameters are not independently observable')
    X,Y = decode(start)
    return X,Y,{
        'method':'Joint original-pixel least squares; two fixed cameras and one rigid target mount',
        'loss':'linear; no outlier removal', 'parameter_count':18,
        'initialization':'Board-centre robot/image alignment; no simulation mount or camera pose',
        'initialization_per_camera':{e:initial[e][2] for e in EYES},
        'corner_order_iterations':iteration+1, 'optimizer_evaluations':fit.nfev,
        'normalized_jacobian_singular_values':singular.tolist(),
        'normalized_jacobian_condition':float(singular[0]/singular[-1]),
        'fit_pixel_rms':float(np.sqrt(np.mean(fit.fun**2)*2)),
        'fit_ids_by_camera':{e:[r['id'] for r in groups[e]] for e in EYES}}
