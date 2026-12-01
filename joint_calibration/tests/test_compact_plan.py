"""The default plan and fixed-board scene must migrate together."""
import json
from pathlib import Path
import numpy as np
import pytest
from eno_calibration.rectification import BoardPose

ROOT=Path(__file__).resolve().parents[1]

@pytest.mark.parametrize('group',['front','rear'])
def test_compact_plan_matches_both_scene_variants(group):
    plan=json.loads((ROOT/'configs'/group/'plan.json').read_text())
    asset=ROOT/'assets/simulation'/group
    assert len(plan)==96 and len({r['id'] for r in plan})==96
    assert sorted({r['station']['distance_axis_m'] for r in plan})==[1.8,2.1]
    assert json.loads((asset/'shared_poses.json').read_text())==plan
    for variant in ['checkerboard','apriltag']:
        folder=asset/variant/'dataset';truth=json.loads((folder/'truth.json').read_text());nominal=json.loads((folder/'nominal.json').read_text())
        W=np.array(truth['world_from_board']);mounts=[]
        assert W[2,3]==.3  # 600 mm board, lower edge at ground z=0.
        assert sorted({r['station']['yaw_offset_deg'] for r in plan})==[-12,0,12]
        assert len({r['board_id'] for r in plan})==12
        assert all(sum(r['board_id']==i for r in plan)==8 for i in range(12))
        for row in plan:
            root=np.array(truth['world_from_base_root'][row['id']]);board=np.array(truth['boards'][str(row['board_id'])])
            assert abs((W[0,3]-root[0,3])-row['station']['distance_axis_m'])<1e-12
            assert abs((root[1,3]-W[1,3])-row['station']['lateral_m'])<1e-12
            mounts.append(np.linalg.inv(root)@W@np.linalg.inv(board))
        np.testing.assert_allclose(mounts,np.broadcast_to(mounts[0],(96,4,4)),atol=1e-12,rtol=0)
        rect=BoardPose(nominal['detector'])
        assert rect.output_size==(2048,1264)
        np.testing.assert_array_equal(nominal['rectified_K'],rect.K)


@pytest.mark.parametrize('group',['front','rear'])
def test_floor_heading_targets_and_fast_fixture(tmp_path,group):
    from eno_calibration.adapters.sdkpy.motion import station_targets
    from eno_calibration.adapters.simulation.physics_worker import PhysicalCapture
    plan=json.loads((ROOT/'configs'/group/'plan.json').read_text())
    targets=station_targets(plan,[.4,-.2,.3],group)
    assert len(targets)==12
    for position in range(4):
        poses=np.array([targets[position*3+i] for i in range(3)])
        np.testing.assert_allclose(poses[:,:2],np.broadcast_to(poses[0,:2],(3,2)),atol=1e-14)
        np.testing.assert_allclose(np.diff(poses[:,2]),np.deg2rad([12,12]),atol=1e-14)
    capture=PhysicalCapture(ROOT,group,tmp_path/'dataset',tmp_path/'preview',experimental_fast=True)
    fixture=json.loads((tmp_path/'dataset/fixture.json').read_text())
    assert fixture['world_from_board'][2][3]==.3
    assert capture.plan[0]==plan[0]
    assert list(dict.fromkeys(r['board_id'] for r in capture.plan))==list(range(12))
    assert capture.motion is None and capture.simulator is None
    truth=json.loads((ROOT/'assets/simulation'/group/'checkerboard/dataset/truth.json').read_text())
    first=np.array(truth['world_from_base_root'][plan[0]['id']])
    initial=np.r_[first[:2,3],np.arctan2(first[1,0],first[0,0])]
    targets=station_targets(plan,initial,group)
    for row in plan:
        root=np.array(truth['world_from_base_root'][row['id']])
        target=targets[row['board_id']]
        np.testing.assert_allclose(target[:2],root[:2,3],atol=1e-12)
        np.testing.assert_allclose([np.cos(target[2]),np.sin(target[2])],root[:2,0],atol=1e-12)
