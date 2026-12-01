import unittest
import numpy as np

from .scene import HOME, build_scene
from .checks import Checks, blend, duration, V_MAX, A_MAX


class ChecksTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _,model,data=build_scene();cls.checks=Checks(model,data)

    def test_home_all_four_cameras_clear(self):
        result,reason=self.checks.check(HOME)
        self.assertIsNone(reason)
        self.assertEqual(len(result['cameras']),4)
        self.assertGreater(result['static_com_margin_m'],.04)
        for metric in result['cameras'].values():
            self.assertEqual(np.shape(metric['corners_px']),(88,2))
            self.assertGreater(metric['min_corner_spacing_px'],10)

    def test_rejects_occlusion_and_invalid_joints(self):
        result,reason=self.checks.check([-.4,-.25,.4])
        self.assertIsNone(result);self.assertIn('occlusion',reason)
        for bad in ([0,0,0],[np.nan,0,0],[0,0]):
            self.assertEqual(self.checks.check(bad)[1],'planning_joint_limit')
        self.assertIsNotNone(self.checks.path(HOME,[-.4,-.25,.4])[1])

    def test_quintic_speed_and_acceleration(self):
        end=np.array([-.4,.35,.45]);t=duration(HOME,end)
        u=np.linspace(0,1,1001)
        velocity=(30*u*u-60*u**3+30*u**4)[:,None]*(end-HOME)/t
        acceleration=(60*u-180*u*u+120*u**3)[:,None]*(end-HOME)/t**2
        self.assertLessEqual(np.abs(velocity).max(),V_MAX+1e-9)
        self.assertLessEqual(np.abs(acceleration).max(),A_MAX+1e-9)
        np.testing.assert_allclose(blend([0,.5,1]),[0,.5,1])


if __name__=='__main__':unittest.main()
