"""Numerical recovery and held-out-data isolation without camera/robot access."""

import unittest
import numpy as np

from Offline_calibration.geometry import from_vector, inverse, pose_vector
from Offline_calibration.verify_intrinsics.mei import MeiCamera
from Offline_calibration.head_camera_extrinsics.solver import (
    EYES, center_initialization, corner_variants, fit_extrinsics, grid_symmetries,
)


def example():
    rng = np.random.default_rng(42)
    x,y = np.meshgrid(np.arange(11)*.006,np.arange(8)*.006)
    points = np.c_[x.ravel(),y.ravel(),np.zeros(88)]
    X = {EYES[0]:from_vector(np.array([.08,-.04,.03,-.03,0,0])),
         EYES[1]:from_vector(np.array([.07,-.04,.03,.03,0,0]))}
    Y = from_vector(np.array([.2,-.1,.3,.01,.025,.05]))
    cameras = {e:MeiCamera(np.array([[1350,0,812],[0,1345,630],[0,0,1]]),
                          np.array([-.01,.24,.001,-.002]),1.53,(1632,1264)) for e in EYES}
    rows=[]
    for i in range(30):
        G=from_vector(np.r_[rng.normal(0,.35,3),rng.uniform([-.2,-.15,.3],[.2,.15,.6])])
        for eye in EYES:
            C=inverse(X[eye])@G@Y
            pixels=cameras[eye].project(points,pose_vector(C))
            variant=i%4
            rows.append(dict(id=str(i),camera_id=eye,use='fit' if i<24 else 'validation',
                             G=G,C=C@grid_symmetries(points)[variant],
                             pixels=corner_variants(pixels)[variant]))
    return rows,cameras,points,X,Y


class SolverTests(unittest.TestCase):
    def test_exact_recovery_with_corner_symmetries_and_validation_isolation(self):
        rows,cameras,points,expected_X,expected_Y=example()
        # Poison every held-out observation: the fit must never inspect them.
        for row in rows:
            if row['use']=='validation':
                row.update(G=np.full((4,4),np.nan),C=np.full((4,4),np.nan),
                           pixels=np.full((88,2),np.nan))
        X,Y,diagnostics=fit_extrinsics(rows,cameras,points)
        for eye in EYES:np.testing.assert_allclose(X[eye],expected_X[eye],atol=1e-8)
        self.assertLess(min(np.linalg.norm(Y-expected_Y@S) for S in grid_symmetries(points)),1e-8)
        self.assertLess(diagnostics['fit_pixel_rms'],1e-8)

    def test_repeated_motion_is_rejected(self):
        rows,_,points,_,_=example()
        with self.assertRaisesRegex(ValueError,'Insufficient independent'):
            center_initialization([rows[0]]*20,points)

    def test_initialization_rejects_validation_views(self):
        rows,_,points,_,_=example()
        with self.assertRaisesRegex(ValueError,'fitting observations'):
            center_initialization(rows,points)


if __name__=='__main__':
    unittest.main()
