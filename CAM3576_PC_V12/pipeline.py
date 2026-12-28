from dataclasses import dataclass
from time import perf_counter as clock
import cv2 as cv

@dataclass(frozen=True)
class Options:
    parallel: bool = True
    interval: int = 1
    compact: bool = True
    gpu_rebuild: bool = True

    def __post_init__(self):
        if self.interval not in (1,2,3,4,6,8): raise ValueError('增强间隔超出范围')

def blank():
    return dict.fromkeys(('capture_ms','resize_ms','udcp_ms','rebuild_ms','yolo_ms','bytetrack_ms',
                          'target_ms','draw_ms','encode_ms','total_ms','update'),0)

def enhance(net, raw, opt, delta, metrics):
    update = delta is None
    gpu = opt.compact and opt.gpu_rebuild and net.dev.type=="cuda"
    r=None
    if update:
        t=clock()
        low=cv.cvtColor(cv.resize(raw,(480,272),interpolation=cv.INTER_AREA),cv.COLOR_BGR2RGB) if opt.compact else net.prepare(raw)
        metrics['resize_ms']=(clock()-t)*1000
        t=clock()
        r=net.compact(low,gpu) if opt.compact else net.residual(low)
        metrics['udcp_ms']=(clock()-t)*1000
        metrics['update']=1
    t=clock()
    if gpu:
        image,delta=net.rebuild_gpu(raw,r,delta)
        metrics["rebuild_ms"]=(clock()-t)*1000
        return image,delta,update
    if update:
        delta=cv.resize(cv.cvtColor(r,cv.COLOR_RGB2BGR),raw.shape[1::-1],interpolation=cv.INTER_LINEAR)
    image=cv.addWeighted(raw,1.,delta,255.,-.49999,dtype=cv.CV_8U)
    metrics['rebuild_ms']=(clock()-t)*1000
    return image,delta,update

def source_type(source):
    if source.isdecimal():return 'USB'
    if source.lower().startswith('rtsp://'):return 'RTSP'
    return 'file'

from threading import Condition, Event, Thread
import math

class LiveSource:
    """Single reader owns the native handle. Only publish the latest decoded image."""
    def __init__(self, source):
        self.kind=source_type(source)
        self.cv=Condition()
        self.stop=Event()
        self.slot=None
        self.fps=30.
        self.dropped=self.generation=0
        self.thread=Thread(target=self._read,args=(source,),name='capture',daemon=True)
        self.thread.start()
        with self.cv:
            ready=self.cv.wait_for(lambda:self.stop.is_set() or self.slot is not None,timeout=9)
        if not ready or self.stop.is_set():
            self.release()
            raise OSError(self.kind+' 无法获取首帧，请检查设备编号、地址或占用情况')

    def _open(self,source):
        if self.kind=='USB':
            c=cv.VideoCapture(int(source),cv.CAP_DSHOW)
            if c.isOpened():
                for prop,v in [(cv.CAP_PROP_FRAME_WIDTH,1920),(cv.CAP_PROP_FRAME_HEIGHT,1080),(cv.CAP_PROP_FPS,30)]: c.set(prop,v)
            return c
        return cv.VideoCapture(source,cv.CAP_FFMPEG,[cv.CAP_PROP_OPEN_TIMEOUT_MSEC,3000,cv.CAP_PROP_READ_TIMEOUT_MSEC,2000])

    def _read(self,source):
        failures=0
        try:
            while failures<(8 if self.generation else 3) and not self.stop.is_set():
                c=None
                count=0
                try:
                    c=self._open(source)
                    while c.isOpened() and not self.stop.is_set():
                        ok,im=c.read()
                        if not ok or im is None:break
                        stamp=clock()
                        with self.cv:
                            if not count:
                                fps=c.get(cv.CAP_PROP_FPS)
                                if math.isfinite(fps) and 1<=fps<=240:self.fps=fps
                                self.generation+=1
                            count+=1
                            if count>=5:failures=0
                            if self.slot is not None:self.dropped+=1
                            self.slot=(im,stamp,self.generation)
                            self.cv.notify_all()
                except (cv.error,ValueError,OSError,OverflowError):pass
                finally:
                    with self.cv:
                        if self.slot is not None:self.dropped+=1
                        self.slot=None
                    if c is not None:c.release()
                failures+=1
                self.stop.wait(.6 if self.generation else .25)
        finally:
            with self.cv:
                self.stop.set(); self.cv.notify_all()

    def latest(self):
        with self.cv:
            self.cv.wait_for(lambda:self.slot is not None or self.stop.is_set(),timeout=11)
            if self.stop.is_set() or self.slot is None:
                raise OSError(self.kind+' 断流，自动重连未成功，请重新打开')
            data,self.slot=self.slot,None
            return (*data,self.dropped)

    def release(self):
        with self.cv:
            self.stop.set(); self.cv.notify_all()
        self.thread.join(timeout=3.5)

