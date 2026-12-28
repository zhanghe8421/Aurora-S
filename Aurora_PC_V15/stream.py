"""One SDK session, bounded input/output mailboxes and a single inference owner."""
from collections import deque,Counter
import csv,json,threading,traceback
from datetime import datetime
from fusion import HERE, Fusion, Config, device, now, StudentV6
from dataclasses import replace
from sampling import Trial

FIELDS='ts_ns,arrival_s,width,height,mode,udcp,interval,updated,inner,outer,tracks,selected,state,zone,x1,y1,x2,y2,score,valid,reason,samples,support,u,v,z_m,range_m,az_deg,el_deg,process_ms,arrival_to_result_ms,dropped_total,flow,predict,spatial,method,inliers,ttc_s,early,candidate_z_m,delta_z_m,delta_xyz_m,reconfirmed,user_target,track_reason,top3,cross_enabled,scale_enabled,scale_index,points_json'.split(',')

class Session:
    fusion_cls = Fusion
    observer = None  # Optional shadow monitor, disabled in the original workbenches.
    def __init__(self,ip,cfg=Config(),tag='LIVE',source=device.capture):
        self.ip,self.source=ip,source
        self.path=HERE/'runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f_'+tag)
        self.path.mkdir(parents=True)
        self.trial=Trial(self.path)
        self.cv=threading.Condition()
        self.stop=threading.Event()
        self.cfg=cfg
        self.arrivals,self.outputs=deque(maxlen=45),deque(maxlen=45)
        self.started=now()
        self.last=self.slot=self.action=None
        self.start_time=datetime.now().astimezone().isoformat()
        self.message='正在连接 …';self.error=self.name=self.tip=''
        self.meta={};self.counts=Counter()
        self.epoch=self.revision=0
        self.reader=threading.Thread(target=self.capture,name='aurora-sdk')
        self.worker=threading.Thread(target=self.process,name='aurora-fusion')
        self.reader.start();self.worker.start()

    def shutdown(self):
        with self.cv:
            self.trial.finish('断开或关闭')
            self.stop.set();self.last=None;self.cv.notify_all()

    def failed(self,exc):
        self.error=str(exc) or type(exc).__name__
        self.shutdown()
        (self.path/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')

    def capture(self):
        try: self.source(self.ip,self.stop,self.emit)
        except Exception as exc: self.failed(exc)
        finally: self.shutdown()

    def emit(self,key,value):
        if key=='status': self.message=value
        elif key=='device': self.name=value
        elif key=='calibration': self.meta=value
        elif key=='aligned':
            t=now()
            with self.cv:
                if self.arrivals and t-self.arrivals[-1]>.8:
                    self.trial.finish('数据中断')
                    self.epoch+=1;self.last=self.action=None;self.arrivals.clear();self.outputs.clear()
                self.arrivals.append(t);self.counts['received']+=1
                if self.slot is not None: self.counts['skipped']+=1
                self.slot=(value,t,self.epoch);self.cv.notify_all()

    def sample(self,text):
        with self.cv:
            if not self.last or now()-self.last[1]>.8:raise ValueError('请等待实时画面')
            self.trial.begin(text,self.last[0])

    def change(self,cfg,action=None):
        with self.cv:
            self.trial.finish('取消、重选或更改配置')
            if (cfg.mode,cfg.cross,cfg.scale)!=(self.cfg.mode,self.cfg.cross,self.cfg.scale):
                self.epoch+=1;self.action=None;self.slot=None
            if action is not None: self.action=action
            self.cfg=cfg;self.last=None;self.revision+=1;self.tip=''
            self.message='加载鱼类检测与追踪 …' if cfg.mode=='fish' else '等待新帧 …'
            if cfg.udcp: self.message+='  /  UDCP V6'

    def view(self):
        with self.cv:
            t=now()
            def hz(q): return (len(q)-1)/(q[-1]-q[0]) if len(q)>1 and t-q[-1]<.8 and q[-1]>q[0] else 0.
            result=self.last
            if self.stop.is_set() or (result and t-result[1]>.8): result=None
            return result,hz(self.arrivals),hz(self.outputs)

    def process(self):
        f=self.fusion_cls();previous=warmup=None
        try:
            with (self.path/'frames.csv').open('w',newline='',encoding='utf-8-sig') as fp:
                wr=csv.writer(fp);wr.writerow(FIELDS)
                while not self.stop.is_set():
                    with self.cv:
                        self.cv.wait_for(lambda:self.slot is not None or self.stop.is_set())
                        if self.stop.is_set():break
                        pair,t,epoch=self.slot;self.slot=None
                        cfg,action,rev=self.cfg,self.action,self.revision;self.action=None
                    if previous!=epoch: f.reset();previous=epoch
                    if action:
                        f.clear()
                        if action[0]=='select':
                            _,frame,xy,old_epoch=action
                            try:
                                if old_epoch!=epoch: raise ValueError('数据源已变，请重选')
                                f.select(frame,xy)
                            except ValueError as exc: self.tip=str(exc)
                    warming=False
                    if cfg.udcp and f.student is None:
                        if warmup is None: warmup=f.pool.submit(StudentV6)
                        if warmup.done() or cfg.mode=='fish' and f.yolo is None:
                            f.student=warmup.result()
                        else:
                            warming=True
                            cfg=replace(cfg,udcp=False)
                    if warmup is not None and not warmup.done() and cfg.mode=='fish' and f.yolo is None:
                        f.student=warmup.result()
                    if cfg.mode=='fish' and f.yolo is None: self.message='正在加载 YOLOv8 和 ByteTrack …'
                    a=f.step(pair,cfg);end=now()
                    with self.cv:
                        if self.stop.is_set():break
                        if rev!=self.revision or epoch!=self.epoch or end-t>.8:
                            self.counts['stale_or_changed']+=1;continue
                        self.trial.push(a,pair[2],pair[3])
                        if self.observer is not None: self.observer.accept(a, epoch, rev)
                        self.last=(a,t,epoch);self.outputs.append(end);self.message='正在后台加载增强，当前为原图' if warming else '采集与处理正常'
                        self.counts['processed']+=1;self.counts[a.zone]+=1
                        self.counts['valid']+=int(a.m['valid']);drops=self.counts['skipped']
                    wr.writerow([a.ts,round(t-self.started,6),a.raw.shape[1],a.raw.shape[0],cfg.mode,int(cfg.udcp),cfg.interval,int(a.updated),cfg.inner,cfg.outer,len(a.rows),a.tid,a.state,a.zone,*(a.box or [None]*4),a.score,int(a.m['valid']),*(a.m.get(k) for k in FIELDS[20:29]),round(a.ms,3),round((end-t)*1000,3),drops,
                        int(cfg.flow),int(cfg.predict),int(cfg.spatial),*(a.m.get(k) for k in FIELDS[35:-1]),
                        json.dumps(a.m.get('points',[]),ensure_ascii=False,separators=(',',':'))])
                    if self.counts['processed']%15==1: fp.flush()
                    if self.observer is not None: self.observer.write(a)  # I/O outside cv
        except Exception as exc: self.failed(exc)
        finally:
            self.shutdown();f.close();self.reader.join()
            report=dict(start=self.start_time,ip=self.ip,device=self.name,calibration=self.meta,counts=dict(self.counts),
                elapsed_s=now()-self.started,error=self.error,udcp_device=str(f.student.dev) if f.student else None,
                yolo_device=str(getattr(f.yolo,'device',None)),note='PC 接收至处理完成；不含传感器、网络和界面。无真值，不评价精度。')
            (self.path/'session.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
