"""PC replay engine. All mutations and I/O live on a single worker."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter as clock
from pipeline import Options, enhance, blank, LiveSource, source_type
import csv, json, math, os, sys
from datetime import datetime
from pathlib import Path
import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('CAM3576_ROOT', HERE.parent))
sys.path.insert(0, str(ROOT/'sim'))
from pc_pipeline_v1 import Patch, DarkChannel
TANK = str(ROOT/'sim/out/pcv1/test_fixture.mp4')
FISH = '@MFT25_BT001'
DEMO = ROOT/'sim/data/external/mft25_yolo_single/images/val'
RESULTS = HERE/'results'

# MFT25 validation excerpts, 25 fps as recorded in seqinfo.ini.
SEQUENCES = {FISH: ('BT-001',1502), '@MFT25_MSK002': ('MSK-002',879),
             '@MFT25_SN013': ('SN-013',1502), '@MFT25_BT005': ('BT-005',919)}
FISH_FRAMES = 200

def fish_frame(source, index, small=False):
    code, first = SEQUENCES[source]
    path = DEMO/f'{code}__{first+index:06d}.jpg'
    raw = cv.imdecode(np.fromfile(path,np.uint8),cv.IMREAD_REDUCED_COLOR_2 if small else cv.IMREAD_COLOR)
    if raw is None: raise ValueError(f'无法读取 {path.name}')
    return raw

class Guard:
    def __init__(self):
        self.stage = self.count = 0

    def update(self, box, w, h, inner, outer):
        if box is None:
            self.__init__()
            return 'HOLD'
        x,y,r,b = box
        center = max(abs((x+r)/w-1),abs((y+b)/h-1))*100
        edge = max(abs(2*x/w-1),abs(2*r/w-1),abs(2*y/h-1),abs(2*b/h-1))*100
        new = 2 if edge >= outer else int(center >= inner)
        if new > self.stage:
            self.stage, self.count = new, 0
        elif new < self.stage and (edge < outer-4 if self.stage==2 else center < inner-4):
            self.count += 1
            if self.count >= 3:
                self.stage, self.count = (1 if center >= inner-4 else 0), 0
        else:
            self.count = 0
        return ['CENTER','WEAK','STRONG'][self.stage]

class Recording:
    def __init__(self, dest, s):
        self.path = dest/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        self.path.mkdir(parents=True)
        self.count = 0
        self.video = None
        self.writer_pool = None
        self.pending = None
        self.files = []
        self.meta = dict(source=source_type(s.source) if s.live else s.source,pipeline=vars(s.options),mode=s.mode,fps=s.fps,resolution=[s.w,s.h],
                         first_frame=s.n,range_valid=False,detector_input='V6' if s.detect_v6 else 'RAW',scope='PC only, no actuator; display mode per frame')
        try:
            if s.w%2 or s.h%2:
                raise ValueError('录像宽高须为偶数，请使用截图保存当前帧')
            self.video = cv.VideoWriter(str(self.path/'tracked.mp4'),cv.VideoWriter_fourcc(*'mp4v'),s.fps,(s.w,s.h))
            if not self.video.isOpened(): raise OSError('无法启动 MP4 编码器')
            if s.live:self.writer_pool=ThreadPoolExecutor(1,thread_name_prefix='encode')
            self.frames = self.table('frames','frame,source_frame,time_s,selected_id,state,zone,cx,cy,range_valid,enhanced,inner_pct,outer_pct,tracks,display_mode,detector_input,parallel,interval,residual_age,dropped,generation')
            self.tracks = self.table('tracks','frame,track_id,class_id,score,x1,y1,x2,y2,selected')
        except Exception:
            self.close('error')
            raise

    def table(self,name,head):
        f = (self.path/(name+'.csv')).open('w',encoding='utf-8-sig',newline='')
        self.files.append(f)
        writer = csv.writer(f)
        writer.writerow(head.split(','))
        return writer

    def write(self,s):
        u=clock()
        if self.writer_pool:
            if self.pending:self.pending.result()
            self.pending=self.writer_pool.submit(self.video.write,s.preview)
        else:self.video.write(s.preview)
        s.timings['encode_ms']=(clock()-u)*1000
        self.count += 1
        cx,cy = s.center or ('','')
        self.frames.writerow([self.count,s.n,round(s.seconds,6),s.selected,s.state,s.zone,cx,cy,0,int(s.enh),*s.bounds,len(s.rows),s.display_mode,'V6' if s.detect_v6 else 'RAW',int(s.options.parallel and not s.detect_v6 and s.mode=="fish" and s.display_mode=="V6"),1 if s.detect_v6 else s.options.interval,s.n-s.last_update if s.v6_frame is not None else '',s.drops,s.generation])
        for x,y,r,b,tid,score,cls in s.rows:
            self.tracks.writerow([self.count,tid,cls,score,x,y,r,b,int(tid==s.selected and s.state=='LOCK')])

    def close(self,reason):
        if self.writer_pool:self.writer_pool.shutdown(wait=True)
        if self.video is not None: self.video.release()
        for f in self.files: f.close()
        if self.pending:self.pending.result()
        (self.path/'summary.json').write_text(json.dumps(dict(self.meta,frames=self.count,stop=reason),ensure_ascii=False,indent=2),encoding='utf-8')

class Engine:
    def __init__(self,dest=RESULTS):
        self.dest, self.cap, self.model, self.rec = dest,None,None,None
        self.enh = self.detect_v6 = False
        self.kind = 'V6'
        self.student = None
        self.bounds = (44,82)
        self.raw = None
        self.last_saved = None
        self.options = Options()
        self.pool = None
        self.live = False
        self.timings = blank()
        self.invalidate()

    def invalidate(self):
        self.delta = self.v6_frame = self.processed = None
        self.last_update = -100

    def tune(self, options):
        self.options = options
        self.invalidate()
        if self.raw is not None: self.draw()

    def finish(self,reason='stop'):
        if self.rec:
            rec,self.rec = self.rec,None
            rec.close(reason)
            self.last_saved = rec.path

    def close(self):
        try: self.finish('close')
        finally:
            if self.cap is not None: self.cap.release()
            self.cap = self.raw = None
            if self.pool is not None:
                self.pool.shutdown(wait=True)
                self.pool = None
            self.invalidate()

    def reset(self):
        self.patch = self.selected = None
        self.missing = self.confirm = 0
        self.guard = Guard()
        self.state = 'MULTI' if self.mode=='fish' else 'READY'
        if self.mode=='roi': self.rows = []

    def load(self,source,mode,preset=False,detect_v6=False):
        self.close()
        self.source,self.mode,self.n = str(source),mode,0
        self.detect_v6 = bool(detect_v6 and mode=='fish')
        self.reset()
        self.enhancer = DarkChannel()
        self.live = source_type(self.source) in ('USB','RTSP')
        self.capture_time = self.first_time = None
        self.generation = self.drops = self.interruptions = 0
        if self.live:
            self.cap = LiveSource(self.source)
            self.fps,self.total = self.cap.fps,0
        elif self.source in SEQUENCES:
            self.fps,self.total = 25.,FISH_FRAMES
        else:
            if not Path(source).is_file(): raise FileNotFoundError(source)
            self.cap = cv.VideoCapture(str(source))
            self.fps = self.cap.get(cv.CAP_PROP_FPS)
            if not self.cap.isOpened() or not math.isfinite(self.fps) or self.fps<=0:
                raise ValueError('录像无法读取，请换一个本地视频文件')
            self.total = max(0,int(self.cap.get(cv.CAP_PROP_FRAME_COUNT)))
        if mode=='fish':
            from ultralytics import YOLO
            from ultralytics.trackers.byte_tracker import BYTETracker
            from common import load_tracker_cfg
            if self.model is None:
                model = ROOT/'sim/weights/mft25_3ep_best.pt'
                if not model.is_file(): raise FileNotFoundError(model)
                self.model = YOLO(str(model))
            self.tracker = BYTETracker(args=load_tracker_cfg(str(ROOT/'src/tracker/bytetrack.yaml')),frame_rate=round(self.fps))
        self.next_frame()
        if preset and self.source==TANK and self.mode=='roi': self.select((622,500,762,592),self.raw,self.rows)

    def next_frame(self):
        t = clock()
        m = self.timings = blank()
        if self.source in SEQUENCES:
            if self.n>=self.total: return self.end()
            raw = fish_frame(self.source,self.n)
        elif self.live:
            raw,stamp,gen,self.drops = self.cap.latest()
            if self.first_time is None: self.first_time = stamp
            if self.n and (gen!=self.generation or stamp-self.capture_time>0.5):
                self.interruptions+=1
                self.reset()
                self.invalidate()
                self.enhancer=DarkChannel()
                if self.mode=='fish': self.tracker.reset()
            self.generation,self.capture_time = gen,stamp
        else:
            ok,raw = self.cap.read()
            if not ok:
                if not self.n or (self.total and self.n+1<self.total): raise ValueError(f'第 {self.n+1} 帧解码失败')
                return self.end()
        if self.n and self.raw.shape!=raw.shape: raise ValueError('录像分辨率发生变化')
        self.raw,self.processed,self.n = raw,None,self.n+1
        self.v6_frame = None
        self.h,self.w = raw.shape[:2]
        m['capture_ms']=(clock()-t)*1000
        need = self.detect_v6 or (self.enh and self.kind=='V6')
        job = None
        if need:
            # Enhanced-input detection has a strict dependency on reconstruction.
            if self.options.parallel and self.mode=='fish' and not self.detect_v6:
                if self.pool is None: self.pool=ThreadPoolExecutor(1,thread_name_prefix='enhance')
                job=self.pool.submit(self.v6)
            else: self.v6()
        try:
            if self.mode=='fish':
                image = self.v6_frame if self.detect_v6 else raw
                u=clock()
                det = self.model.predict(image,conf=.1,imgsz=640,verbose=False)[0].boxes.cpu().numpy()
                m['yolo_ms']=(clock()-u)*1000
                u=clock()
                self.rows = [(*map(float,t[:4]),int(t[4]),float(t[5]),int(t[6])) for t in self.tracker.update(det,image)]
                m['bytetrack_ms']=(clock()-u)*1000
            u=clock()
            self.track()
            m['target_ms']=(clock()-u)*1000
        finally:
            if job is not None: job.result()
        u=clock()
        self.draw()
        m['draw_ms']=(clock()-u)*1000
        if self.rec: self.rec.write(self)
        m['total_ms']=(clock()-t)*1000
        return True

    def end(self):
        self.finish('end')
        return False

    def track(self):
        if self.patch is not None:
            box,self.state,score = self.patch.update(cv.cvtColor(self.raw,cv.COLOR_BGR2GRAY),self.fps)
            self.rows = [] if box is None else [(*box,1,score,-1)]
        elif self.selected is not None:
            if self.missing>=2*self.fps: self.state = 'RESELECT'
            elif not any(t[4]==self.selected for t in self.rows):
                self.state,self.confirm = 'SEARCH',0
                self.missing += 1
            elif self.missing and self.confirm<2:
                self.state = 'CONFIRM'
                self.confirm += 1
                self.missing += 1
            else:
                self.state,self.missing,self.confirm = 'LOCK',0,0
        self.locate()

    def locate(self):
        box = next((t[:4] for t in self.rows if self.state=='LOCK' and t[4]==self.selected),None)
        self.center = ((box[0]+box[2])/2,(box[1]+box[3])/2) if box else None
        self.zone = self.guard.update(box,self.w,self.h,*self.bounds)

    def select(self,coords,raw,rows,epoch=None):
        if self.live and epoch is not None and epoch!=self.interruptions:
            raise ValueError('画面已中断，需在新画面重新选择')
        # Use exactly the frame on which mouse-down occurred, even if one frame was pending.
        x,y,r,b = coords
        if self.mode=='roi':
            if min(r-x,b-y)<12: raise ValueError('请框选至少 12 × 12 像素的区域')
            try: p = Patch(cv.cvtColor(raw,cv.COLOR_BGR2GRAY),(x,y,r-x,b-y))
            except ValueError: raise ValueError('纹理不足，请把文字或物体边缘框进去') from None
            self.reset()
            self.patch,self.selected = p,1
        else:
            hits = [t[4] for t in rows if t[0]<=x<=t[2] and t[1]<=y<=t[3]]
            if len(hits)!=1: raise ValueError('请选择一个绿色框内没有重叠的位置')
            self.reset()
            self.selected = hits[0]
        self.track()
        self.draw()

    def clear(self):
        self.reset()
        self.locate()
        self.draw()

    @property
    def seconds(self):
        return self.capture_time-self.first_time if self.live else (self.n-1)/self.fps

    def v6(self):
        if self.student is None:
            from student import StudentV6
            self.student = StudentV6()
        if self.v6_frame is None:
            self.v6_frame,self.delta,updated=enhance(self.student,self.raw,self.options,
                None if self.detect_v6 or self.n-self.last_update>=self.options.interval else self.delta,self.timings)
            if updated: self.last_update=self.n
        return self.v6_frame

    @property
    def display_mode(self):
        return self.kind if self.enh else 'RAW'

    def configure(self,enh,inner,outer,kind='V6'):
        if not 0<inner<outer<100: raise ValueError('内框必须小于外框')
        if kind not in ('V6','BG+'): raise ValueError('Unknown display mode')
        if self.enh!=enh or self.kind!=kind:
            if not self.detect_v6: self.invalidate()
            self.kind = kind
            self.enhancer,self.processed = DarkChannel(),None
        self.enh = enh
        if self.bounds!=(inner,outer):
            self.bounds,self.guard = (inner,outer),Guard()
            self.locate()
        self.draw()

    def draw(self):
        if self.enh and self.processed is None: self.processed = self.v6() if self.kind=='V6' else self.enhancer(self.raw)
        im = (self.processed if self.enh else self.raw).copy()
        w,h = self.w,self.h
        for size,color in zip(self.bounds,[(204,215,30),(59,145,255)]):
            x,y=round(w*(100-size)/200),round(h*(100-size)/200)
            cv.rectangle(im,(x,y),(w-x-1,h-y-1),color,2)
        for x,y,r,b,tid,score,cls in self.rows:
            active = tid==self.selected and self.state=='LOCK'
            color = (60,233,255) if active else (135,236,85)
            cv.rectangle(im,(round(x),round(y)),(round(r),round(b)),color,4 if active else 2)
            label = ('ROI' if cls==-1 else f'#{tid}')+f' {score:.2f}'
            for ink,thick in [((10,20,25),4),(color,2)]:
                cv.putText(im,label,(max(1,int(x)),max(22,int(y)-7)),0,.65,ink,thick,cv.LINE_AA)
        if self.center: cv.drawMarker(im,tuple(map(round,self.center)),(60,233,255),cv.MARKER_CROSS,22,3)
        label = f'{self.n:05d}   {self.state}  {self.selected or "-"}   |   {self.zone}   |   {self.display_mode} / IN:{"V6" if self.detect_v6 else "RAW"}   |   Z: N/A'
        scale = min(.78,w/1250)
        tw,th = cv.getTextSize(label,0,scale,2)[0]
        cv.rectangle(im,(0,0),(tw+24,th+22),(32,26,10),-1)
        cv.putText(im,label,(10,th+9),0,scale,(235,250,248),2,cv.LINE_AA)
        self.preview = im

    def record(self):
        if self.rec: self.finish()
        else:
            self.rec = Recording(self.dest,self)
            self.rec.write(self)

    def snap(self):
        self.dest.mkdir(exist_ok=True,parents=True)
        path = self.dest/datetime.now().strftime('frame_%Y%m%d_%H%M%S_%f.png')
        cv.imencode('.png',self.preview)[1].tofile(path)
        self.last_saved = path
