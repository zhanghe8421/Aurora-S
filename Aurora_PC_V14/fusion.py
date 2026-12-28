"""Aurora V1.4. All models and target state belong to one processing worker."""
import sys, os, math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter as now
import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parent
AB = HERE.parent/'Aurora_PC_V13AB'
V12 = HERE.parent/'CAM3576_PC_V12'
sys.path[:0] = [str(AB), str(V12)]
os.environ.setdefault('YOLO_AUTOINSTALL','False')
import device, geometry, engine
from scale_patch import ScalePatch
from identity_manager import Identity
from reliability import FlowAssist, Spatial, Approach
from pipeline import Options, enhance, blank
from student import StudentV6


def invalid(reason, n=0, k=0):
    return dict(valid=False,reason=reason,samples=n,support=k)


def depth_roi(z, cal, box):
    """Use a measured pixel, not an angle at the box center with depth from elsewhere."""
    if box is None: return invalid('未锁定目标')
    if z is None: return invalid('无同步深度')
    x,y,r,b=box
    h,w=z.shape
    x,y,r,b=max(x,0),max(y,0),min(w,r),min(h,b)
    if min(r-x,b-y)<9: return invalid('目标过小')
    cx,cy=(x+r)/2,(y+b)/2
    def axis(a,b):
        return np.unique(np.linspace(max(a+2,a+.25*(b-a)),min(b-3,a+.75*(b-a)),3).round().astype(int))
    points=[geometry.measure(z,cal,(int(u),int(v))) for u in axis(x,r) for v in axis(y,b)]
    good=[m for m in points if m['valid']]
    n=len(points)
    def details(group):
        return [dict(u=m['u'],v=m['v'],status='bad' if not m['valid'] else ('in' if m in group else 'out'),
                     reason=m.get('reason',''),z=m.get('z_m')) for m in points]
    if len(good)<math.ceil(.6*n):return dict(invalid('有效测点不足',n,0),points=details([]))
    median=float(np.median([m['z_m'] for m in good]))
    tol=max(.02,.06*median)
    group=[m for m in good if abs(m['z_m']-median)<=tol]
    if len(group)<max(math.ceil(.6*n),math.ceil(.75*len(good))):
        return dict(invalid('多层深度，缩小选框',n,len(group)),points=details(group))
    dist=lambda m: (m['u']-cx)**2+(m['v']-cy)**2
    center=min(points,key=dist)
    if center['valid'] and center not in group: return dict(invalid('中心与周围深度冲突',n,len(group)),points=details(group))
    return dict(min(group,key=dist),samples=n,support=len(group),points=details(group))


@dataclass(frozen=True)
class Config:
    mode: str='roi'
    udcp: bool=False
    inner: int=44
    outer: int=82
    interval: int=2
    flow: bool=True
    predict: bool=False
    spatial: bool=True
    cross: bool=False
    scale: bool=True
    def __post_init__(self):
        if self.mode not in ('roi','fish') or not 5<self.inner<self.outer-4<96: raise ValueError('警戒框比例或模式错误')
        if self.interval not in (1,2,4): raise ValueError('增强间隔应为 1、2 或 4')


@dataclass
class Result:
    ts: int
    cfg: Config
    raw: np.ndarray
    rgb: np.ndarray
    rows: list
    tid: object
    box: object
    state: str
    zone: str
    m: dict
    score: object
    ms: float
    updated: bool
    warning: str


class Guard:
    # Compare pixel distances before division: 72/50 - 1 can round below 44%.
    def __init__(self): self.stage=self.count=0
    def update(self,box,w,h,inner,outer,early=False):
        if box is None:
            self.stage=self.count=0
            return 'HOLD'
        x,y,r,b=box
        center=max(abs(x+r-w)*100/w,abs(y+b-h)*100/h)
        edge=max(abs(2*x-w)*100/w,abs(2*r-w)*100/w,abs(2*y-h)*100/h,abs(2*b-h)*100/h)
        new=2 if early or edge>=outer else int(center>=inner)
        if new>self.stage: self.stage,self.count=new,0
        elif new<self.stage and (edge<outer-4 if self.stage==2 else center<inner-4):
            self.count+=1
            if self.count>=3: self.stage,self.count=int(center>=inner-4),0
        else: self.count=0
        return ('CENTER','WEAK','STRONG')[self.stage]

class Fusion:
    def __init__(self,fps=15):
        self.uid=0
        self.fps=fps
        self.yolo=self.student=None
        self.pool=ThreadPoolExecutor(1,thread_name_prefix='display-udcp')
        self.reset()

    def close(self): self.pool.shutdown(wait=True)

    def reset(self):
        self.mode=self.tracker=self.delta=self.last_ts=self.shape=None
        self.age=0
        self.clear()

    def clear(self):
        self.identity=None
        self.tid=self.patch=self.lost=None
        self.guard=Guard()
        self.space=Spatial();self.approach=Approach();self.flow=None
        self.enable_flow=True
        self.state='IDLE'

    def select(self, frame, xyxy):
        self.clear()
        if frame.cfg.mode!=self.mode: raise ValueError('模式已改变，请重选')
        x,y,r,b=map(int,xyxy)
        if self.mode=='roi':
            if min(r-x,b-y)<12: raise ValueError('框选过小，请至少选取原图 12 × 12 像素')
            try: self.patch=engine.Patch(cv.cvtColor(frame.raw,cv.COLOR_BGR2GRAY),(x,y,r-x,b-y))
            except ValueError: raise ValueError('纹理不足，请框住带文字或图案的区域') from None
            if frame.cfg.scale:self.patch=ScalePatch(self.patch)
            self.flow=FlowAssist(cv.cvtColor(frame.raw,cv.COLOR_BGR2GRAY),frame.ts)
            self.tid=1
        else:
            hits=[t[4] for t in frame.rows if t[0]<=x<t[2] and t[1]<=y<t[3]]
            if len(hits)!=1: raise ValueError('请点击单个鱼框的非重叠区域')
            self.tid=hits[0]
            self.uid+=1
            row=next(r for r in frame.rows if r[4]==self.tid)
            self.identity=Identity(self.uid,frame.ts,frame.raw,row,'full' if frame.cfg.cross else 'same')
        self.state='LOCK'

    def detect(self,bgr):
        if self.yolo is None:
            from ultralytics import YOLO
            self.yolo=YOLO(str(engine.ROOT/'sim/weights/mft25_3ep_best.pt'))
        if self.tracker is None:
            from ultralytics.trackers.byte_tracker import BYTETracker
            from common import load_tracker_cfg
            self.tracker=BYTETracker(args=load_tracker_cfg(str(engine.ROOT/'src/tracker/bytetrack.yaml')),frame_rate=self.fps)
        det=self.yolo.predict(bgr,conf=.1,imgsz=640,verbose=False)[0].boxes.cpu().numpy()
        return [(*map(float,t[:4]),int(t[4]),float(t[5]),int(t[6])) for t in self.tracker.update(det,bgr)]

    def locate(self,ts,raw,rows):
        if self.tid is None: return None,None
        if self.state=='RESELECT' or (self.lost is not None and ts-self.lost>=2_000_000_000):
            self.state='RESELECT'
            return None,None
        if self.identity is not None:
            box,self.state,score=self.identity.update(ts,raw,rows)
            self.tid=self.identity.tid
            return box,score
        if self.patch is None:
            # A bare ID without a selection profile is never sufficient.
            self.state='RESELECT'
            return None,None
        gray=cv.cvtColor(raw,cv.COLOR_BGR2GRAY)
        box,self.state,score=self.flow.update(self.patch,gray,ts,self.fps,self.enable_flow)
        if self.state!='LOCK':
            if self.lost is None: self.lost=ts
            return None,score
        self.lost=None
        return box,score

    def _display(self,raw,cfg):
        if self.student is None: self.student=StudentV6()
        im,self.delta,updated=enhance(self.student,raw,Options(interval=cfg.interval),
            self.delta if self.age<cfg.interval else None,blank())
        self.age=1 if updated else self.age+1
        return im,updated

    def step(self,pair,cfg):
        start=now()
        ts,rgb,z,cal=pair
        if z is not None:
            if z.shape!=rgb.shape[:2]: raise ValueError('校正图和深度尺寸不同')
            _,_,cx,cy=geometry.validate(cal,z.shape)
        if self.last_ts is not None and ts<=self.last_ts: raise ValueError('时间戳重复或倒退')
        if self.mode!=cfg.mode or self.shape!=rgb.shape or (self.last_ts is not None and ts-self.last_ts>800_000_000):
            self.reset()
        self.mode,self.last_ts,self.shape=cfg.mode,ts,rgb.shape
        raw=cv.cvtColor(rgb,cv.COLOR_GRAY2BGR if rgb.ndim==2 else cv.COLOR_RGB2BGR)
        h,w=raw.shape[:2]
        future=self.pool.submit(self._display,raw,cfg) if cfg.udcp else None
        if not future: self.delta=None
        try:
            rows=self.detect(raw) if cfg.mode=='fish' else []
            self.enable_flow=cfg.flow
            old_id=self.tid
            box,score=self.locate(ts,raw,rows)
            m=depth_roi(z,cal,box)
            if z is not None and self.tid is None and cfg.mode=='roi':
                point=(round(float(cx)),round(float(cy)))
                m['axis']=geometry.measure(z,cal,point)
            if cfg.spatial:
                m,conflict=self.space.check(ts,box,m)
                if conflict:
                    self.state='RESELECT';box=None;score=None
                    if self.identity is not None:
                        # A spatial veto is terminal. Never publish a rejected takeover as selected.
                        self.tid=old_id
                        self.identity.reason='spatial_block'
                        self.identity.ranks=[]
            else:self.space=Spatial()
            ttc=self.approach.estimate(ts,box,w,h)
            early=cfg.predict and ttc is not None and ttc<=.30
            zone=self.guard.update(box,w,h,cfg.inner,cfg.outer,early)
            m.update(ttc_s=ttc,early=early,method=(self.flow.method if self.flow and score is not None else ('ID' if box else '等待')),
                     inliers=self.flow.inliers if self.flow and score is not None else 0)
            if self.identity is not None:
                ident=self.identity
                m.update(user_target=ident.uid,track_reason='spatial_block' if self.state=='RESELECT' and self.space.blocked else ident.reason,
                         top3=ident.ranks,cross_enabled=cfg.cross,method='身份复核')
            elif self.patch is not None:
                m.update(scale_index=getattr(self.patch,'index',0),scale_enabled=cfg.scale)
        finally:
            image,updated=future.result() if future else (raw,False)
        return Result(ts,cfg,raw,cv.cvtColor(image,cv.COLOR_BGR2RGB),rows,self.tid,box,self.state,
                      zone,m,score,(now()-start)*1000,updated,'')

