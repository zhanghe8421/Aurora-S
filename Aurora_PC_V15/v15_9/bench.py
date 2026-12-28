"""Three side-by-side observers. No motor output. Live capture requires explicit opt-in."""
import json, math, shutil, time, uuid
from types import SimpleNamespace
import cv2 as cv
import numpy as np
from fusion import AB, Config, device, geometry, now
from stream import Session
from v15_5_console import filter_depth
from v15_5d.stabilizer import Stabilizer
from v15_9.protocol import (BUILD, CASES, EXTRA, HEADER, NAMES, TAGS, Trial, check_models,
                            check_row, make_models, require, save, versions)


class Trio:
    def __init__(self,seed,roi,number):
        self.models=make_models();self.filters={k:Stabilizer('D7') for k in TAGS}
        self.generation=number;self.roi=roi;self.previous={};self.lost=set();self.re_losses=dict.fromkeys(TAGS,0)
        g=cv.cvtColor(seed['bgr'],cv.COLOR_BGR2GRAY)
        for m in self.models.values():m.select(int(seed['ts_ns']),g,seed['z_m'],roi)
        x,y,r,b=roi;self.template=g[y:b,x:r].copy()

    def process(self,a,skips):
        start=now();g=cv.cvtColor(a.raw,cv.COLOR_BGR2GRAY);g.flags.writeable=False
        x,y,r,b=self.roi;sim=cv.matchTemplate(g[y:b,x:r],self.template,cv.TM_CCOEFF_NORMED)[0,0]
        row=dict(build=BUILD,selection=self.generation,skipped_total=skips,similarity=float(sim),pair_ms=0.)
        for k,m in self.models.items():
            tic=now();e=m.update(a.ts,g,a.preview_depth);a.outcomes[k]=e
            f=self.filters[k].update(a.ts/1e9,None if e.depth_m is None else e.depth_m*1000,e.box,e.state=='LOCK',9,self.generation)
            if e.state!='LOCK':
                if k in self.lost and self.previous.get(k)=='LOCK':self.re_losses[k]+=1
                self.lost.add(k)
            self.previous[k]=e.state
            scale=None
            if e.box:
                l,t,u,v=e.box;scale=math.sqrt((u-l)*(v-t)/self.template.size)
            values=dict(ts_ns=m.ts,state=e.state,reason=e.reason,votes=e.votes,depth_votes=e.depth_votes,hits=e.confirmations,
                        box=e.box,z_m=e.depth_m,d7=f.state,candidate_mm=f.mm if f.state=='OUTPUT' else None,
                        ms=round((now()-tic)*1000,4),score=e.score,box_scale=scale,re_losses=self.re_losses[k],budget_s=e.budget_s)
            row.update({k+'_'+key:v for key,v in values.items()})
        for k in TAGS[1:]:
            row.update({k+'_'+key:self.models[k].diag.get(key) for key in EXTRA})
        row['pair_ms']=round((now()-start)*1000,4)
        a.dual=row
        check_row(dict(trial_id='preview',frame=1,ts_ns=a.ts,arrival_s=0,phase='preview',**row))


class Bench(Session):
    def __init__(self,*,live=False,source=None):
        require((live and source is None) or (not live and source is not None),'请选择实物或模拟输入')
        self.simulated=not live;self.versions=versions();check_models(make_models())
        self.active=self.finished=self.trio=self.initial=self.roi=None
        self.generation=self.ready=0;self.last_input=None;self.finish_error=''
        tag=uuid.uuid4().hex[:10] + ('_V159_SIM' if self.simulated else '_V159_LIVE')
        super().__init__('192.168.11.1' if live else 'SIM',Config(),tag,source=device.capture if live else source)

    def clear(self):
        with self.cv:
            require(not self.active,'录制中不能重选')
            self.trio=self.initial=self.roi=None;self.ready=0;self.revision+=1;self.last=None

    def select_box(self,frame,roi):
        a,_,ep=frame
        with self.cv:
            require(not self.active and ep==self.epoch and self.view()[0] is not None,'录制中或连接中断')
            seed=dict(ts_ns=a.ts,bgr=a.raw.copy(),z_m=a.preview_depth.copy())
            # Use the drawn image, but do not treat drag time as a sensor outage.
            seed['selected_ts_ns']=a.ts;seed['ts_ns']=self.last[0].ts
            trio=Trio(seed,tuple(roi),self.generation+1)
            self.initial=seed;self.trio=trio;self.generation+=1;self.roi=tuple(roi)
            self.ready=0;self.revision+=1;self.last=None

    def begin(self,case,seconds=3):
        require(case in CASES and seconds in (.5,1,2,3,4,5),'试验类型或时间无效')
        require(versions()==self.versions,'版本被修改，请退出并重新核验')
        require(shutil.disk_usage(self.path).free>=2*1024**3,'请至少保留 2 GB 空间')
        with self.cv:
            require(not self.active and self.trio and self.ready>=10 and self.view()[0],'三版尚未稳定锁定')
            check_models(self.trio.models);a=self.last[0]
            check_row(dict(trial_id='preflight',frame=1,ts_ns=a.ts,arrival_s=0,phase='preflight',**a.dual))
            seed=dict(self.initial,ts_ns=a.ts)
            trio=Trio(seed,self.roi,self.generation)
            trial=Trial(self,case,seconds,seed)
            self.trio=trio;self.active=trial;self.ready=0;self.revision+=1;self.slot=None
            return trial

    def operator_action(self,act):
        with self.cv:
            if not self.active or not self.view()[0] or not self.active.started:return False
            try:return self.active.mark(act,time.monotonic())
            except OSError as exc:self.active.error='EVENT_WRITE: '+str(exc);return False

    def advance(self,abort=None):
        with self.cv:
            trial=self.active
            if trial is None:
                a=self.finished;self.finished=None;return a
            try:
                why=abort or ('STREAM_LOST' if not self.view()[0] else trial.advance(time.monotonic()))
            except OSError as exc:why='EVENT_WRITE: '+str(exc)
            if not why:return None
            self.active=None;self.clear()
        try:trial.close(why)
        except Exception as exc:
            trial.reason='SAVE_FAILED: '+str(exc);trial.meta.update(state='REVIEW',reason=trial.reason,audit={});self.finish_error=trial.reason
        return trial

    def emit(self,key,value):
        if key=='aligned':
            with self.cv:
                t=int(value[0]);old=self.last_input
                if old is not None and t<=old:raise ValueError('时间戳重复或倒退')
                if old is not None and (t-old>800_000_000 or (self.arrivals and now()-self.arrivals[-1]>.8)):
                    if self.active:self.active.error='STREAM_GAP'
                    else:self.clear()
                self.last_input=t
                return super().emit(key,(*value,time.monotonic()))
        super().emit(key,value)

    def process(self):
        session=dict(build=BUILD,algorithms=NAMES,versions=self.versions,simulated=self.simulated,control=False,
                     header=HEADER,start=self.start_time,mode='V159_SIM' if self.simulated else 'V159_LIVE')
        try:
            save(self.path/'session.json',session)
            while not self.stop.is_set():
                with self.cv:
                    self.cv.wait_for(lambda:self.stop.is_set() or self.slot is not None)
                    if self.stop.is_set():break
                    pair,at,epoch=self.slot;self.slot=None;rev=self.revision;trio=self.trio;skips=self.counts['skipped']
                ts,rgb,z,cal,arrival=pair;geometry.validate(cal,z.shape)
                require(z.shape==rgb.shape[:2] and rgb.dtype==np.uint8 and z.dtype==np.float32,'图像和深度格式错误')
                raw=cv.cvtColor(rgb,cv.COLOR_GRAY2BGR if rgb.ndim==2 else cv.COLOR_RGB2BGR)
                a=SimpleNamespace(ts=int(ts),raw=raw,original_z=z,preview_depth=filter_depth(z),dual={},outcomes={})
                a.preview_depth.flags.writeable=False
                if trio:trio.process(a,skips)
                with self.cv:
                    if self.stop.is_set() or rev!=self.revision or epoch!=self.epoch:continue
                    good=trio and all(e.state=='LOCK' and e.depth_m is not None for e in a.outcomes.values())
                    self.ready=min(10,self.ready+1) if good else 0
                    if self.active:self.active.add(a,arrival)
                    self.last=(a,at,epoch);self.outputs.append(now());self.counts['processed']+=1;self.cv.notify_all()
        except Exception as exc:
            if self.active:self.active.error='PROCESS: '+str(exc)
            self.failed(exc)
        finally:
            self.reader.join()
            with self.cv:
                if self.active:self.finished=self.advance('STREAM_LOST')
            session.update(device=self.name,error=self.error,counts=dict(self.counts),calibration=self.meta)
            save(self.path/'session.json',session)


class Demo:
    """Local synthetic source. No camera, no disk access except calibration."""
    def __init__(self):
        self.mode='A';self.hold=False;self.motion_start=0.
        self.cal=json.loads((AB/'demo_calibration.json').read_text('utf-8-sig'))['depth_calib']
        rng=np.random.default_rng(308);self.a=rng.integers(25,225,(22,24),dtype=np.uint8);self.b=self.a.copy()
        self.b[:,::2]=rng.integers(10,245,(22,12),dtype=np.uint8)
    def prepare(self,case):
        self.mode='start30' if case=='D04' else 'A'
    def act(self,case):
        self.motion_start=now();self.mode='motion' if case=='D10' else 'empty'
    def reveal(self,case):
        self.mode={'D01':'A','D02':'near35','D03':'near30','D04':'far','D05':'side','D06':'combined',
                   'D07':'empty','D08':'Bnear','D09':'B','D10':'A'}[case]
    def __call__(self,ip,stop,emit):
        require(ip=='SIM','模拟输入不能连接设备');emit('device','SIM / 无设备');emit('calibration',self.cal)
        while not stop.wait(.069):
            if self.hold:continue
            mode=self.mode;g=np.full((224,416),70,np.uint8);d=np.zeros(g.shape,np.float32)
            if mode!='empty':
                scale,dx,depth={'near35':(40/35,0,.35),'near30':(40/30,0,.30),'start30':(1.,0,.30),
                                'far':(.75,0,.40),'side':(1.,11,.4),'combined':(40/35,12,.35),
                                'missing':(1.,0,0.),'B':(1.,0,.40),'Bnear':(40/30,0,.30)}.get(mode,(1.,0,.40))
                if mode=='motion':
                    depth=.4-.1*math.sin(math.pi*min(1.,(now()-self.motion_start)/8))**2
                    scale=.4/depth
                w,h=round(24*scale),round(22*scale);x=208+dx-w//2;y=112-h//2
                g[y:y+h,x:x+w]=cv.resize(self.b if mode.startswith('B') else self.a,(w,h),interpolation=cv.INTER_AREA if scale<1 else cv.INTER_LINEAR)
                d[y:y+h,x:x+w]=depth
            emit('aligned',(time.monotonic_ns(),g,d,self.cal))
