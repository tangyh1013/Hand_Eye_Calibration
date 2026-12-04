"""One camera reader; independent latest-frame video, borrowed SDK device lifetime."""
import time
import cv2
from eno_runtime.lifecycle import ThreadResident
from ...live_preview import push


class VideoPreview(ThreadResident):
    def __init__(self,cameras,rectifiers,destination,*,fps=30.,width=960,on_tick=None):
        super().__init__('calibration-video')
        self.cameras=cameras;self.destination=destination;self.period=1./fps
        self.on_tick=on_tick
        self.maps={}
        for name,rectifier in rectifiers.items():
            w,h=rectifier.output_size;scale=min(1.,width/w)
            size=(round(w*scale),round(h*scale))
            self.maps[name]=tuple(cv2.resize(m,size,interpolation=cv2.INTER_LINEAR) for m in rectifier.maps)

    def __enter__(self):
        try:self.start();self.wait_ready(5.)
        except BaseException:self.request_stop();self.close();raise
        return self

    def __exit__(self,*_):
        self.request_stop();self.close()

    def read_bundle(self):
        self.check()
        slot=self.cameras.slot
        return slot.get() if slot is not None else None

    def run(self):
        self.ready.set();previous=None;count=0;started=time.monotonic()
        while not self.stop_event.is_set():
            tick=time.monotonic();bundle=self.cameras.read_bundle()
            acquired=time.monotonic()
            if self.on_tick is not None:
                self.on_tick()
            if bundle is not None:
                stamps=bundle.metadata['sensor_timestamp_us']
                identity=tuple(sorted(stamps.items()))
                if identity!=previous:
                    images={}
                    for name,raw in bundle.images.items():
                        frame=cv2.remap(raw,*self.maps[name],cv2.INTER_LINEAR)
                        ok,jpg=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,80])
                        if not ok:raise RuntimeError('Live video encoding failed')
                        images[name]=jpg.tobytes()
                    count+=1;now=time.monotonic()
                    push(self.destination,'video',dict(timestamp=now,sequence=count,
                        fps=count/max(now-started,.001),source_stamps_us=stamps,
                        exposure_age_ms=(time.time()-min(stamps.values())/1e6)*1000,
                        processing_ms=(now-tick)*1000,acquisition_ms=(acquired-tick)*1000,encoding_ms=(now-acquired)*1000),images)
                    previous=identity
            self.stop_event.wait(max(0.,self.period-(time.monotonic()-tick)))
