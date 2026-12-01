from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
from eno_calibration.adapters.sdkpy.motion import JointTrajectory
from eno_calibration.adapters.sdkpy.steering import SteerTransition


def test_reorientation_reuses_sdk_curve_and_preserves_processor_state():
    transition=SteerTransition(JointTrajectory,np.full(4,29.007))
    target=np.array([2.,-1.,2.5,-2.])
    frame=Mock(return_value=SimpleNamespace(steer_transition_state='reorienting',steer_positions=target,wheel_velocities=np.zeros(4)))
    processor=Mock()
    q,w,v=transition.command(10.,np.zeros(4),processor,frame)
    np.testing.assert_array_equal(q,0.)
    duration=transition.curve.duration
    for t in np.linspace(.001,duration,300):
        q,w,v=transition.command(10.+t,np.zeros(4),processor,frame)
        assert np.max(abs(v))<=8.+1e-9
        np.testing.assert_array_equal(w,0.)
        assert np.all(q>=np.minimum(0.,target)-1e-9) and np.all(q<=np.maximum(0.,target)+1e-9)
    # Account for floating-point subtraction at the exact endpoint.
    if transition.curve is not None:transition.command(10.+duration+1e-6,target,processor,frame)
    assert frame.call_count==1
    processor.reset.assert_not_called()
    assert transition.curve is None


def test_passthrough_preserves_sdk_braking_and_clear_cancels_curve():
    transition=SteerTransition(JointTrajectory,np.full(4,29.007));processor=Mock()
    for phase,wheels in [('normal',[1.]*4),('braking',[.1]*4),('reorienting',[.01]*4)]:
        frame=SimpleNamespace(steer_transition_state=phase,steer_positions=[1.]*4,wheel_velocities=wheels)
        q,w,v=transition.command(0.,np.zeros(4),processor,lambda:frame)
        np.testing.assert_array_equal(w,wheels)
        np.testing.assert_array_equal(q,frame.steer_positions)
        assert transition.curve is None
    frame=SimpleNamespace(steer_transition_state='reorienting',steer_positions=[1.]*4,wheel_velocities=[0.]*4)
    transition.command(1.,np.zeros(4),processor,lambda:frame)
    assert transition.curve is not None
    transition.clear()
    assert transition.curve is None
    processor.reset.assert_not_called()
