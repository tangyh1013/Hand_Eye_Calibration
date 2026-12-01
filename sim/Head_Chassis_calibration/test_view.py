import unittest
import numpy as np

from .view import Coverage,sample


class TimelineTests(unittest.TestCase):
    def setUp(self):
        self.plan={'duration_s':5.,'segments':[{'start_s':0.,'move_s':3.,'hold_s':2.,
                     'start_q_rad':[-.7,0,0],'target_q_rad':[-.8,.2,.1]}]}

    def test_capture_is_one_second_into_stationary_hold(self):
        q,phase=sample(self.plan,4.)
        np.testing.assert_allclose(q,[-.8,.2,.1]);self.assertEqual(phase,'HOLD')
        np.testing.assert_allclose(sample(self.plan,1.5)[0],[-.75,.1,.05])
        self.assertEqual(sample(self.plan,20.)[1],'DONE')

    def test_coverage_counts_captures_and_clears_after_restart(self):
        from .scene import CAMERAS
        item={'capture_time_s':4.,'metrics':{'cameras':{n:{'corners_px':[[10,10],[30,10],[30,30],[10,30]]} for n in CAMERAS}}}
        coverage=Coverage({'captures':[item]})
        coverage.update(3.9);self.assertEqual(coverage.completed,0)
        coverage.update(4.);self.assertEqual(coverage.completed,1)
        self.assertGreater(coverage.masks[CAMERAS[0]].sum(),0)
        coverage.update(0.);self.assertEqual(coverage.masks[CAMERAS[0]].sum(),0)


if __name__=='__main__':unittest.main()
