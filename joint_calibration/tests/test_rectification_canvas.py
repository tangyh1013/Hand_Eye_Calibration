import json
from pathlib import Path
import numpy as np
from eno_calibration.rectification import BoardPose


def test_wider_mei_canvas_preserves_all_original_rays_exactly():
    cfg=json.loads((Path(__file__).resolve().parents[1]/'configs/front/nominal.json').read_text())['detector']
    original=BoardPose(cfg)
    wide=BoardPose(dict(cfg,rectified_size=[2048,1264]))
    assert wide.size==original.size==(1632,1264)
    assert wide.output_size==(2048,1264)
    assert wide.K[0,0]==original.K[0,0] and wide.K[1,1]==original.K[1,1]
    assert wide.K[0,2]-original.K[0,2]==208
    for before,after in zip(original.maps,wide.maps):
        np.testing.assert_array_equal(before,after[:,208:-208])
    # New rays map to actual raw sensor pixels, rather than padded black pixels.
    x,y=wide.maps
    assert 0<x[632,-1]<1632 and 0<y[632,-1]<1264
