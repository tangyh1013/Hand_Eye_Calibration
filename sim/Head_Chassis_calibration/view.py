"""Replay the fixed-base waist plan with four live cameras and capture coverage."""

import argparse
from pathlib import Path
import time

import cv2
import numpy as np

from .capture import load_plan, save_image
from .checks import blend
from .plan import DEFAULT_OUTPUT
from .render import Renderer, camera_panel
from .scene import CAMERAS, WIDTH, HEIGHT, set_joints

WINDOW='Head + chassis cameras | Fixed base | Waist calibration'


def sample(plan,elapsed):
    elapsed=float(np.clip(elapsed,0,plan['duration_s']))
    for segment in plan['segments']:
        local=elapsed-segment['start_s']
        if local < segment['move_s']+segment['hold_s']:
            start=np.array(segment['start_q_rad']);target=np.array(segment['target_q_rad'])
            return start+blend(local/segment['move_s'])*(target-start),('MOVE' if local<segment['move_s'] else 'HOLD')
    return np.array(plan['segments'][-1]['target_q_rad']),'DONE'


class Coverage:
    def __init__(self,plan):
        self.captures=plan['captures'];self.completed=-1
        self.masks={n:np.zeros((HEIGHT,WIDTH),np.uint8) for n in CAMERAS}

    def update(self,elapsed):
        count=sum(c['capture_time_s']<=elapsed for c in self.captures)
        if count==self.completed:return
        if count<self.completed or self.completed<0:
            for mask in self.masks.values():mask[:]=0
            self.completed=0
        for capture in self.captures[self.completed:count]:
            for name,mask in self.masks.items():
                uv=np.asarray(capture['metrics']['cameras'][name]['corners_px'],np.float32)
                cv2.fillConvexPoly(mask,np.rint(cv2.convexHull(uv)).astype(np.int32),1)
        self.completed=count

    def overlay(self,images):
        result={}
        for name,image in images.items():
            image=image.copy()
            mask=cv2.resize(self.masks[name],(image.shape[1],image.shape[0]),interpolation=cv2.INTER_NEAREST)>0
            image[mask]=(.45*image[mask]+.55*np.array([59,174,83])).astype(np.uint8)
            result[name]=image
        return result

    def status(self):
        head=[100*self.masks[n].mean() for n in CAMERAS[:2]]
        bottom=[100*self.masks[n].mean() for n in CAMERAS[2:]]
        return f'Captured {self.completed}/{len(self.captures)} | corner coverage: head {head[0]:.1f}/{head[1]:.1f}% | bottom {bottom[0]:.1f}/{bottom[1]:.1f}%'


def legacy_main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=DEFAULT_OUTPUT/'trajectory.json')
    parser.add_argument('--speed',type=float,default=1.)
    parser.add_argument('--start-at',type=float,default=0.)
    parser.add_argument('--paused',action='store_true')
    parser.add_argument('--coverage',action='store_true')
    parser.add_argument('--snapshot',type=Path,help='Render the live dashboard once and exit without a GUI')
    args=parser.parse_args()
    if not np.isfinite(args.speed) or args.speed<=0 or not np.isfinite(args.start_at) or args.start_at<0:
        parser.error('speed must be finite and positive; start-at must be finite and nonnegative')
    plan,model,data=load_plan(args.plan);coverage=Coverage(plan)
    renderer=Renderer(model,width=816,height=632,face_size=640)
    elapsed=min(args.start_at,plan['duration_s']);paused=args.paused;show_coverage=args.coverage
    cv2.setNumThreads(2)
    cached_key=cached_panel=None

    def frame():
        nonlocal cached_key,cached_panel
        q,phase=sample(plan,elapsed);set_joints(model,data,q);data.time=elapsed
        key=(elapsed,paused,show_coverage)
        if key==cached_key:return cached_panel
        coverage.update(elapsed)
        images={n:renderer.image(data,n) for n in CAMERAS}
        if show_coverage:images=coverage.overlay(images)
        title=f'SIM | {elapsed:.1f}/{plan["duration_s"]:.1f} s | {phase} | {args.speed:g}x'+(' | PAUSED' if paused else '')
        panel=camera_panel(images,title=title)
        footer=np.full((66,1280,3),[24,32,42],np.uint8)
        for y,text in [(24,coverage.status()),(50,'Space pause | R restart | C coverage | S save | Q close | BASE + BOTTOM CAMERAS FIXED')]:
            cv2.putText(footer,text,(12,y),cv2.FONT_HERSHEY_SIMPLEX,.58,(235,240,245),1,cv2.LINE_AA)
        cached_key=key;cached_panel=np.vstack([panel,footer])
        return cached_panel

    if args.snapshot:
        try:save_image(args.snapshot,frame())
        finally:renderer.close()
        print(f'Saved {args.snapshot.resolve()}',flush=True)
        return

    from mujoco import viewer
    keys=[]
    cv2.namedWindow(WINDOW,cv2.WINDOW_NORMAL);cv2.resizeWindow(WINDOW,960,898)
    print('Simulation only: fixed base/bottom, upper waist motion. Space pause, C coverage, R restart, S save, Q close.',flush=True)
    try:
        with viewer.launch_passive(model,data,key_callback=keys.append) as window:
            window.cam.lookat[:]=[.55,0,.60];window.cam.distance=2.6
            window.cam.azimuth=70;window.cam.elevation=-20
            window.opt.geomgroup[:]=1;window.opt.geomgroup[4]=0;window.opt.sitegroup[:]=0
            last=time.monotonic();running=True
            while running and window.is_running():
                now=time.monotonic()
                if not paused:elapsed=min(plan['duration_s'],elapsed+(now-last)*args.speed)
                last=now
                with window.lock():panel=frame()
                window.sync();cv2.imshow(WINDOW,cv2.cvtColor(panel,cv2.COLOR_RGB2BGR))
                key=cv2.waitKey(15)
                if key>=0:keys.append(key&255)
                while keys:
                    key=keys.pop(0)
                    if key in (27,256,ord('q'),ord('Q')):running=False
                    elif key==32:paused=not paused
                    elif key in (ord('r'),ord('R')):elapsed=0
                    elif key in (ord('c'),ord('C')):show_coverage=not show_coverage
                    elif key in (ord('s'),ord('S')):
                        save_image(args.plan.parent/'live_snapshots'/f'{elapsed:08.2f}s.png',panel)
                if cv2.getWindowProperty(WINDOW,cv2.WND_PROP_VISIBLE)<1:break
    finally:
        renderer.close();cv2.destroyAllWindows()


def main():
    import sys
    from .front_sim import main as front_main
    front_main([*sys.argv[1:],'--view'])


if __name__=='__main__':main()
