"""Image-only planar board pose. No robot or simulator dependency."""
import cv2
import numpy as np

RADIAL_TERMS = ('dfx', 'dfy', 'k1', 'k2')
ASYMMETRIC_TERMS = RADIAL_TERMS + (
    'dx_x2', 'dx_xy', 'dx_y2', 'dx_x2y', 'dx_xy2', 'dx_y3',
    'dy_x2', 'dy_xy', 'dy_y2', 'dy_x3', 'dy_x2y', 'dy_xy2',
)


def correct_rectified_rays(uv, coefficients):
    dfx, dfy, k1, k2 = coefficients[:4]
    x, y = uv.T
    x2, y2 = x*x, y*y
    radius2 = x2 + y2
    corrected = uv * (1 + k1*radius2 + k2*radius2**2)[:, None]
    if len(coefficients) == len(ASYMMETRIC_TERMS):
        # The omitted x³ and y³ components are already represented by k1.
        quadratic = (x2, x*y, y2)
        corrected[:, 0] += np.column_stack((*quadratic, x2*y, x*y2, y2*y)) @ coefficients[4:10]
        corrected[:, 1] += np.column_stack((*quadratic, x2*x, x2*y, x*y2)) @ coefficients[10:16]
    return corrected * [1 + dfx, 1 + dfy]


def mei_project(rays, K, D, xi):
    """Project 3-D optical coordinates into native Mei image pixels."""
    x, y = np.moveaxis(rays[..., :2], -1, 0) / (rays[..., 2] + xi*np.linalg.norm(rays, axis=-1))
    k1, k2, p1, p2 = D
    r2 = x*x + y*y
    radial = 1 + k1*r2 + k2*r2*r2
    xd = x*radial + 2*p1*x*y + p2*(r2 + 2*x*x)
    yd = y*radial + p1*(r2 + 2*y*y) + 2*p2*x*y
    return np.stack((K[0,0]*xd + K[0,1]*yd + K[0,2], K[1,1]*yd + K[1,2]), axis=-1)


class BoardPose:
    def __init__(self, config):
        self.cfg = config
        self.size = (int(config['width']), int(config['height']))
        self.output_size = tuple(int(x) for x in config.get('rectified_size', self.size))
        if len(self.output_size) != 2 or min(self.output_size) <= 0:
            raise ValueError('Invalid rectified size')
        self.calibrated = config['calibrated'] is True
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
        self.detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), params)
        half = config['tag_size_m']/2
        corners = np.array([[-half, half, 0], [half, half, 0],
                            [half, -half, 0], [-half, -half, 0]], dtype=float)
        self.points = {i: corners + [sign*config['tag_center_spacing_m']/2, 0, 0]
                       for i, sign in [(0, -1), (1, 1)]}
        if not self.calibrated:
            return
        K = np.asarray(config['K'], dtype=float)
        D = np.asarray(config['D'], dtype=float)
        if K.shape != (3, 3) or D.ndim != 1 or not np.isfinite(K).all() or not np.isfinite(D).all() or min(K[0, 0], K[1, 1]) <= 0:
            raise ValueError('Supply measured K (3x3) and D (array) before calibrated=true')
        self.K = K.copy()
        model = config['model']
        if model == 'pinhole':
            self.maps = cv2.initUndistortRectifyMap(K, D, np.eye(3), self.K, self.size, cv2.CV_32FC1)
        elif model == 'fisheye':
            self.maps = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), self.K, self.size, cv2.CV_32FC1)
        elif model == 'mei':
            xi = float(config['xi'])
            if not np.isfinite(xi):
                raise ValueError('MEI requires finite measured xi')
            w, h = self.output_size
            focal = self.size[0]/2
            self.K = np.array([[focal, 0, (w-1)/2], [0, focal, (h-1)/2], [0, 0, 1.]])
            if len(D) != 4 or xi < 0:
                raise ValueError('MEI expects D=[k1,k2,p1,p2] and xi>=0')
            # Same inverse remap as existing docking mei_project; no omnidir build required.
            u, v = np.meshgrid(np.arange(w), np.arange(h))
            rays = np.stack(((u-self.K[0,2])/self.K[0,0], (v-self.K[1,2])/self.K[1,1], np.ones_like(u)), axis=-1)
            uv = mei_project(rays, K, D, xi)
            self.maps = (uv[..., 0].astype('float32'), uv[..., 1].astype('float32'))
        else:
            raise ValueError('Unsupported calibration model: '+str(model))

    def estimate(self, image):
        if image.shape[1::-1] != self.size:
            raise ValueError('Image dimensions differ from camera.json; calibration scaling is not assumed')
        image = cv2.remap(image, *self.maps, cv2.INTER_LINEAR) if self.calibrated else image.copy()
        corners, ids, _ = self.detector.detectMarkers(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        result = dict(valid=False, state='not_detected', calibrated=self.calibrated, detected_ids=[])
        if ids is None:
            return result, image
        cv2.aruco.drawDetectedMarkers(image, corners, ids)
        selected = [(self.points[int(i)], p.reshape(4, 2)) for i, p in zip(ids.ravel(), corners) if int(i) in self.points]
        result['detected_ids'] = [int(i) for i in ids.ravel() if int(i) in self.points]
        if not selected:
            return result, image
        if len(set(result['detected_ids'])) != len(selected):
            result['state'] = 'duplicate_id'
            return result, image
        if not self.calibrated:
            result['state'] = 'calibration_required'
            return result, image
        obj = np.concatenate([a for a, _ in selected]).astype(float)
        pixels = np.concatenate([b for _, b in selected]).astype(float)
        ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, pixels, self.K, None, flags=cv2.SOLVEPNP_IPPE)
        candidates = []
        if ok:
            for r, t in zip(rvecs, tvecs):
                R = cv2.Rodrigues(r)[0]
                if not np.isfinite(R).all() or not np.isfinite(t).all():
                    continue
                if np.min((obj@R.T+t.ravel())[:, 2]) <= 0 or np.dot(R[:, 2], t.ravel()) >= 0:
                    continue
                projected = cv2.projectPoints(obj, r, t, self.K, None)[0].reshape(-1, 2)
                rms = float(np.sqrt(np.mean(np.sum((projected-pixels)**2, axis=1))))
                candidates.append((rms, r, t, R))
        if not candidates:
            result['state'] = 'pose_rejected'
            return result, image
        candidates.sort(key=lambda a: a[0])
        rms, r, t, R = candidates[0]
        gap = candidates[1][0]-rms if len(candidates) > 1 else None
        result.update(reprojection_rms_px=rms, alternate_gap_px=gap)
        if rms > self.cfg['max_reprojection_error_px']:
            result['state'] = 'reprojection_rejected'
        elif gap is not None and gap < self.cfg['ambiguity_gap_px']:
            result['state'] = 'ambiguous'
        else:
            result.update(valid=True, state='localized', camera_from_board=dict(position_m=t.ravel().tolist(), rotation=R.tolist()))
            cv2.drawFrameAxes(image, self.K, None, r, t, .04)
        return result, image
