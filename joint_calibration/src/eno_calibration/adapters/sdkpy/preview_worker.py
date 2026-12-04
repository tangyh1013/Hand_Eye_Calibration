"""Read-only four-camera preview; uses the same rectification/detection/publisher."""
import argparse
import json
from pathlib import Path
import signal
import time
import cv2
from eno_sdkpy.cameras import SdkCameraGroup
from .exposure import independent_frame_config
from .process_signals import camera_cancellation
from .video_preview import VideoPreview
from .intrinsics import cache_file, resolve as resolve_intrinsics
from ...storage import write_json
from ...rectification import BoardPose
from ...checkerboard import detect, object_points
from ...preview import Publisher


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--group',choices=['front','rear'],required=True)
    parser.add_argument('--publish',type=Path,required=True)
    args=parser.parse_args()
    config=json.loads((args.root/'configs'/args.group/'hardware.json').read_text())
    config,evidence=resolve_intrinsics(config,cache_path=cache_file(args.group))
    write_json(args.publish.parent/'factory_intrinsics.json',evidence)
    display=json.loads((args.root/'configs/web.json').read_text())
    # Simulation placement guides are not a hardware mount/FOV measurement.
    display['guide_bounds_by_mount']={};display['guide_bounds_by_camera']={}
    display['alignment_before_capture']=bool(config.get('initial_alignment',{}).get('enabled',False))
    display['separate_live_video']=True
    publisher=Publisher(args.publish,display,True)
    rectify={n:BoardPose(c) for n,c in config['intrinsics'].items()}
    stop=False
    def cancel(*_):
        nonlocal stop
        stop=True
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,cancel)
    last=time.monotonic();count=0
    with SdkCameraGroup(independent_frame_config(config)) as cameras, camera_cancellation(cancel), VideoPreview(cameras,rectify,args.publish) as video:
        while not stop:
            frames=video.read_bundle()
            if frames is None:
                if time.monotonic()-last>30:
                    raise TimeoutError('No fresh frame from every camera within 30 seconds')
                time.sleep(.01)
                continue
            last=time.monotonic();count+=1
            images={};record=dict(id=count,cameras={})
            for name in config['camera_ids']:
                raw=frames.images[name]
                sensor_stamp=frames.metadata['sensor_timestamp_us'][name]
                if raw.shape[1::-1]!=rectify[name].size:
                    raise ValueError('Camera dimensions differ from configured intrinsics')
                rect=cv2.remap(raw,*rectify[name].maps,cv2.INTER_LINEAR)
                points,details=detect(cv2.cvtColor(rect,cv2.COLOR_BGR2GRAY))
                images[name]=rect
                record['cameras'][name]=dict(accepted=points is not None,reason=details['reason'],
                    pixels=[] if points is None else points.tolist(),object_points=[] if points is None else object_points().tolist(),
                    sensor_timestamp_us=int(sensor_stamp))
            publisher.publish(record,images,0,0)

if __name__=='__main__':main()
