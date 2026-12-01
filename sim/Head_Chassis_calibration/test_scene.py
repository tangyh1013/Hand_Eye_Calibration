"""Run with python -m unittest sim.Head_Chassis_calibration.test_scene."""

import unittest
import tempfile
import mujoco
import numpy as np

from sim.common.robot_model import load_fixed_robot
from .scene import HOME, JOINTS, board_transform, build_scene, camera_pose, save_scene, set_joints


class SceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec, cls.model, cls.data = build_scene()
        _, cls.original, cls.reference = load_fixed_robot()

    def test_upper_waist_matches_original_urdf_and_bottom_stays_fixed(self):
        m,d=self.model,self.data
        set_joints(m,d,HOME)
        bottoms=[camera_pose(d,n) for n in ('chassis_left','chassis_right')]
        head_start=d.body('body_face').xpos.copy()
        for q in [HOME,[-.8,.2,.2],[-.4,-.3,-.3],[-1,.4,0]]:
            set_joints(m,d,q)
            for name,angle in zip(JOINTS,q):
                self.reference.qpos[self.original.joint(name).qposadr[0]]=angle
            mujoco.mj_fwdPosition(self.original,self.reference)
            for name in ['base_link','waist_link1','body_face','l_wrist','r_wrist']:
                np.testing.assert_allclose(d.body(name).xpos,self.reference.body(name).xpos,atol=1e-10)
                np.testing.assert_allclose(d.body(name).xmat,self.reference.body(name).xmat,atol=1e-10)
            for name,expected in zip(('chassis_left','chassis_right'),bottoms):
                p,R=camera_pose(d,name)
                np.testing.assert_allclose(p,expected[0],atol=1e-12)
                np.testing.assert_allclose(R,expected[1],atol=1e-12)
        self.assertGreater(np.linalg.norm(d.body('body_face').xpos-head_start),.05)

    def test_board_back_lower_edge_touches_floor(self):
        for angle in (75.,80.,85.):
            p,R=board_transform(1.25,angle)
            lower_rear=p+R@np.array([0,.3,.012])
            self.assertAlmostEqual(lower_rear[2],0.,places=12)
            self.assertLess((-R[:,2])[0],-.9)

    def test_saved_scene_preserves_all_poses_without_xml_rounding(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=save_scene(self.spec,self.model,tmp)
            loaded=mujoco.MjModel.from_binary_path(str(path))
        replay=mujoco.MjData(loaded)
        for q in [HOME,[-.8,.2,.2],[-.4,-.3,-.3]]:
            set_joints(self.model,self.data,q);set_joints(loaded,replay,q)
            for field in ('xpos','xmat','cam_xpos','cam_xmat'):
                np.testing.assert_allclose(getattr(self.data,field),getattr(replay,field),atol=1e-12,rtol=0)


if __name__=='__main__':
    unittest.main()
