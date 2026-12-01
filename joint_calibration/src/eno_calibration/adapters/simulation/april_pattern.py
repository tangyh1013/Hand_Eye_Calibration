import numpy as np

MARKERS=[{'id':row*4+col,'board_position_m':[-.28+col*(.56/3),.19-row*.19,0.]} for row in range(3) for col in range(4)]
SPEC={'type':'apriltag_grid','family':'tag36h11','columns':4,'rows':3,'tag_side_m':.16,
      'board_width_m':.8,'board_height_m':.6,'pattern_width_m':.72,'pattern_height_m':.54,'markers':MARKERS}

def object_points(identity):
    return np.array(MARKERS[identity]['board_position_m'])+np.array([[-1,1,0],[1,1,0],[1,-1,0],[-1,-1,0]])*.08

def add_aprilboard(spec):
    import mujoco
    from eno_mujoco.charging_visual import add_apriltag
    tag={'id':0,'size_m':.16,'white_border_m':.01,'height_m':.7,'surface_offset_m':.001,
         'surface_lateral_m':0.,'markers':MARKERS}
    add_apriltag(spec,tag,[-1.9,.8,0])
    spec.body('docking_apriltag').add_geom(name='april_common_white_board',type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[.4,.3,.00005],pos=[0,0,-.0002],rgba=[1,1,1,1],contype=0,conaffinity=0,group=0)
