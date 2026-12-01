"""Resolve each physical camera's factory Mei calibration before opening control."""
from copy import deepcopy
from dataclasses import asdict
from stark_sdk_py.media import CameraSet


def resolve(config):
    """Read EEPROM via SDK (CRC checked); never substitute example intrinsics."""
    ids=list(config['camera_ids'].values())
    if any(not isinstance(n,str) or not n for n in ids) or len(set(ids))!=len(ids):
        raise ValueError('Four distinct physical camera IDs must be bound before EEPROM read')
    cameras=CameraSet.from_dict({'cameras':[
        dict(id=n,**{k:config[k] for k in ('width','height','fps')}) for n in ids
    ]},config['model'])
    if {s.id for s in cameras.specs}!=set(ids):
        raise ValueError('SDK catalog does not provide all requested physical cameras')
    native=cameras.load_argus_calibrations()
    sized=cameras.frame_calibrations(native)
    if set(sized)!=set(ids):
        raise ValueError('Missing factory calibration for a requested camera')
    resolved=deepcopy(config)
    evidence=dict(source='SDK CameraSet.load_argus_calibrations',
                  scaling='full-frame; sensor crop must be disabled',
                  native={n:asdict(v) for n,v in native.items()},
                  captured={n:asdict(v) for n,v in sized.items()},
                  camera_ids=config['camera_ids'])
    for logical,physical in config['camera_ids'].items():
        intr=sized[physical].intrinsics
        if any(abs(getattr(intr,n))>1e-12 for n in ('k3','k5','k6')):
            raise ValueError(f'{physical}: unsupported nonzero EEPROM k3/k5/k6')
        # All cameras map to the same rectified canvas for the reference solver.
        resolved['intrinsics'][logical].update(
            width=intr.width,height=intr.height,calibrated=True,model='mei',
            K=[[intr.fx,0.,intr.cx],[0.,intr.fy,intr.cy],[0.,0.,1.]],
            D=[intr.k1,intr.k2,intr.p1,intr.p2],xi=intr.xi,
            source='eeprom',serial=sized[physical].serial)
    resolved['intrinsics_source']='eeprom'
    resolved['intrinsics_status']='factory_eeprom_read_and_crc_verified'
    return resolved,evidence
