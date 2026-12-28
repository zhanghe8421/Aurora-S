"""One physical or simulated producer. Each committed frame is shared by all observers."""
from collections import deque
import copy,json, math, shutil, time, uuid
from types import SimpleNamespace
import cv2 as cv
import numpy as np
from fusion import AB, Config, device, geometry, Guard, now
from stream import Session
from v15_5_console import filter_depth
from v15_5d.stabilizer import Stabilizer
from v15_9.bench import Bench as BaseBench
from v15_10.events import Visibility, preflight
from v15_15.protocol import (BUILD,CASES,EXTRA,HEADER,NAMES,TAGS,NEW,Trial,check_models,
                            check_row,make_models,require,save,versions,duration)


from v15_12.bench import regions,foreground_mask,Demo as BaseDemo
from v15_15.protocol import NEGATIVE,COVER,FIXED


def support(depth,box,z):
    if not box or z is None:return 0.
    x,y,r,b=box;padx=(r-x)//4;pady=(b-y)//4
    core=depth[y+pady:b-pady,x+padx:r-padx]
    return round(float(np.mean(np.abs(core-z)<=max(.035,.1*z))),4) if core.size else 0.


class Pair:
    def __init__(self,seed,roi,number,cal,extended=False):
        self.cal=cal;self.intrinsics=geometry.validate(cal,seed['z_m'].shape)
        self.models=make_models(extended);self.filters={k:Stabilizer('D7') for k in TAGS}
        self.guards={k:Guard() for k in TAGS};self.errors={};self.indices=0
        self.generation=number;self.roi=tuple(roi);self.previous={};self.lost=set();self.re_losses=dict.fromkeys(TAGS,0)
        g=cv.cvtColor(seed['bgr'],cv.COLOR_BGR2GRAY);self.selected_z=seed['z_m']
        for k,model in self.models.items():
            try:model.select(int(seed['ts_ns']),g,self.selected_z,self.roi)
            except ValueError as exc:
                if k==NEW:raise
                self.errors[k]=str(exc)
        self.profile=self.models[NEW].selection;self.corrected=self.profile['selected']
        self.hint=Visibility(self.corrected);self.recent=deque(maxlen=10);self.check=('WAIT',None,None)
        self.assist_start=None;self.assist_run=0
        self.seed_cores=regions(self.models[NEW],SimpleNamespace(box=self.corrected))
        self.mask=foreground_mask(self.selected_z,self.roi,self.profile['plane_m'])

    def armed_copy(self,ts):
        # Only clone an untouched selection; never reuse preview decisions or its filter history.
        require(self.indices==0,'不是原始选框快照')
        fresh=copy.deepcopy(self)
        for model in fresh.models.values():
            model.ts=model.last_measurement=int(ts)
            model.history[0]=(int(ts),*model.history[0][1:])
        return fresh

    def process(self,a,skips,preview=False):
        start=now();g=cv.cvtColor(a.raw,cv.COLOR_BGR2GRAY);g.flags.writeable=False;self.indices+=1
        require(self.intrinsics==geometry.validate(a.cal,a.preview_depth.shape),'运行期间标定变动，请重新选框')
        if preview:
            self.recent.append(a.preview_depth)
            if len(self.recent)==10:self.check=preflight(self.selected_z,self.recent,self.profile.get('witness',self.corrected))
        self.hint.step(self.indices,a.ts,g,a.preview_depth)
        row=dict(build=BUILD,selection=self.generation,skipped_total=skips,pair_ms=0.,manual_roi=self.roi,
                 corrected_roi=self.corrected,**{k:self.profile[k] for k in ('action','quality','coverage','fill','cores')},
                 auto_lost=self.hint.lost,auto_visible=self.hint.back)
        fx,fy,cx,cy=self.intrinsics;h,w=g.shape
        for k,m in self.models.items():
            tic=now()
            if k in self.errors:
                e=SimpleNamespace(state='UNAVAILABLE',reason='init_rejected',votes=0,depth_votes=0,confirmations=0,
                                  box=None,depth_m=None,score=0.,budget_s=0.)
            else:
                e=m.update(a.ts,g,a.preview_depth);require(m.ts==a.ts,'算法时间戳不匹配')
            a.outcomes[k]=e;z=e.depth_m
            f=self.filters[k].update(a.ts/1e9,None if z is None else z*1000,e.box,e.state=='LOCK',9,self.generation)
            if e.state!='LOCK':
                if k in self.lost and self.previous.get(k)=='LOCK':self.re_losses[k]+=1
                self.lost.add(k)
            self.previous[k]=e.state
            x=y=dist=az=el=scale=None
            if e.box:
                l,t,r,b=e.box;left,top,right,bottom=m.roi
                scale=math.sqrt((r-l)*(b-t)/((right-left)*(bottom-top)))
                if z is not None:
                    x=float(((l+r-1)/2-cx)*z/fx);y=float(((t+b-1)/2-cy)*z/fy)
                    dist=math.hypot(x,y,z);az=math.degrees(math.atan2(x,z));el=math.degrees(math.atan2(-y,math.hypot(x,z)))
            level='SPACE' if z is not None else 'IMAGE' if e.box else e.state if e.state in ('UNAVAILABLE','RESELECT') else 'SEARCH'
            zone=self.guards[k].update(e.box,w,h,44,82)
            vals=dict(ts_ns=a.ts,state=e.state,reason=e.reason,votes=e.votes,depth_votes=e.depth_votes,hits=e.confirmations,
                      box=e.box,z_m=z,d7=f.state,candidate_mm=f.mm if f.state=='OUTPUT' else None,
                      ms=round((now()-tic)*1000,4),score=e.score,box_scale=scale,re_losses=self.re_losses[k],budget_s=e.budget_s,
                      level=level,zone=zone,x_m=x,y_m=y,range_m=dist,az_deg=az,el_deg=el)
            row.update({k+'_'+key:v for key,v in vals.items()})
        top=self.models[NEW];a.cores=regions(top,a.outcomes[NEW]);a.profile=self.profile
        e=a.outcomes[NEW];a.witness_roi=self.profile.get('witness')
        active=int(bool(top.diag.get('witness')))
        if active:
            if not self.assist_run:self.assist_start=a.ts
            self.assist_run+=1
        else:self.assist_start=a.ts;self.assist_run=0
        diag=dict(top.diag,witness=active,witness_roi=a.witness_roi,assist_run=self.assist_run,
                  assist_ms=round((a.ts-self.assist_start)/1e6,4),depth_support=support(a.preview_depth,e.box,e.depth_m))
        row.update({NEW+'_'+key:diag.get(key) for key in EXTRA});row['pair_ms']=round((now()-start)*1000,4)
        a.dual=row;check_row(dict(trial_id='preview',frame=self.indices,ts_ns=a.ts,arrival_s=0,phase='preview',**row))


class Bench(BaseBench):
    def __init__(self,*,live=False,source=None):
        require((live and source is None) or (not live and source is not None),'请选择实物或模拟输入')
        self.extended=False;self.simulated=not live;self.versions=versions();check_models(make_models(),False)
        self.template=None;self.active=self.finished=self.trio=self.initial=self.roi=None
        self.generation=self.ready=0;self.last_input=None;self.finish_error=''
        tag=uuid.uuid4().hex[:10]+('_V1515_SIM' if self.simulated else '_V1515_LIVE')
        Session.__init__(self,'192.168.11.1' if live else 'SIM',Config(),tag,source=device.capture if live else source)

    def clear(self):
        with self.cv:
            super().clear();self.template=None

    def select_box(self,frame,roi,extended=False):
        a,_,ep=frame
        with self.cv:
            require(not self.active and ep==self.epoch and self.view()[0] is not None,'录制中或连接中断')
            seed=dict(ts_ns=self.last[0].ts,bgr=a.raw.copy(),z_m=a.preview_depth.copy(),selected_ts_ns=a.ts)
            self.clear()  # Invalid re-selection must not silently keep the old target.
            revision=self.revision
        # Computing foreground regions may be slow; keep the capture mailbox live.
        pair_model=Pair(seed,roi,self.generation+1,a.cal,extended)
        require(not pair_model.errors,'基准初始化失败，请重新框选')
        with self.cv:
            # clear() invalidates the last preview until the next aligned pair.
            require(revision==self.revision and self.epoch==ep and not self.stop.is_set() and not self.active,'输入已变化，请重选')
            if self.last:seed['ts_ns']=self.last[0].ts
            self.template=pair_model;pair_model=self.template.armed_copy(seed['ts_ns'])
            self.revision+=1;self.slot=None;self.last=None
            self.initial=seed;self.trio=pair_model;self.generation+=1;self.roi=tuple(roi);self.extended=extended

    def begin(self,case,seconds=3):
        planned=duration(case,seconds)
        require(versions()==self.versions,'代码变动，请退出后重启')
        require(shutil.disk_usage(self.path).free>=2*1024**3,'至少保留 2 GB 空间')
        with self.cv:
            require(not self.active and self.trio and self.ready>=10 and self.view()[0],'两版 尚未稳定锁定')
            require(self.extended==(case in NEGATIVE),'搜索配置变动，请重选目标')
            require(self.trio.check[0]=='READY','选框深度与实时画面不符，重新框选')
            check_models(self.trio.models,self.extended);a=self.last[0]
            check_row(dict(trial_id='preflight',frame=1,ts_ns=a.ts,arrival_s=0,phase='preflight',**a.dual))
            seed=dict(self.initial,ts_ns=a.ts);pair_model=self.template.armed_copy(a.ts)
            require(pair_model.profile==self.trio.profile and pair_model.errors==self.trio.errors,'初始化不可重复')
            trial=Trial(self,case,planned,seed)
            self.trio=pair_model;self.active=trial;self.ready=0;self.revision+=1;self.slot=None
            return trial

    def process(self):
        session=dict(build=BUILD,algorithms=NAMES,versions=self.versions,simulated=self.simulated,control=False,
                     header=HEADER,start=self.start_time,mode='V1515_SIM' if self.simulated else 'V1515_LIVE')
        try:
            save(self.path/'session.json',session)
            while not self.stop.is_set():
                with self.cv:
                    self.cv.wait_for(lambda:self.stop.is_set() or self.slot is not None)
                    if self.stop.is_set():break
                    pair,at,epoch=self.slot;self.slot=None;rev=self.revision;pair_model=self.trio;preview=self.active is None;skips=self.counts['skipped']
                ts,rgb,z,cal,arrival=pair;geometry.validate(cal,z.shape)
                require(z.shape==rgb.shape[:2] and rgb.dtype==np.uint8 and z.dtype==np.float32,'图像和深度格式错误')
                raw=cv.cvtColor(rgb,cv.COLOR_GRAY2BGR if rgb.ndim==2 else cv.COLOR_RGB2BGR)
                a=SimpleNamespace(ts=int(ts),raw=raw,original_z=z,preview_depth=filter_depth(z),dual={},outcomes={},cal=cal)
                a.preview_depth.flags.writeable=False
                if pair_model:pair_model.process(a,skips,preview)
                with self.cv:
                    if self.stop.is_set() or rev!=self.revision or epoch!=self.epoch:continue
                    good=pair_model and all(a.dual[k+'_level']=='SPACE' for k in TAGS)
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


class Demo(BaseDemo):
    """Disjoint from SDK. F12 simulates relative motion, not camera calibration."""
    def __init__(self):
        super().__init__();self.prepare('F01')
        self.background=np.random.default_rng(1515).integers(38,68,(224,416),dtype=np.uint8)

    @staticmethod
    def roi(case):
        return {'F05':(186,90,230,134),'F06':(192,90,236,134)}.get(case,(189,93,227,131))

    def pair(self,progress=None):
        case,phase,when=self.config
        u=min(1.,max(0.,(now()-when)/FIXED.get(case,3))) if progress is None else progress
        f=math.sin(math.pi*u)**2 if phase=='action' else 0.
        dx=dy=angle=0;depth=.40;scale=1.
        if case in ('F02','F05','F06'):
            depth=.30+.10*f;scale=.30/depth
        elif case in ('F03','F10'):dx=round(130*f)
        elif case=='F04':dy=round(78*f)
        elif case=='F07':angle=12*f
        elif case=='F11':dx=round(165*f)
        elif case=='F12':dx=round(-64*f)
        g=np.roll(self.background,dx,axis=1) if case=='F12' else np.full((224,416),60,np.uint8)
        d=np.zeros(g.shape,np.float32)
        if case in COVER and phase=='action':return g,d
        size=round(38*scale);x=208+dx-size//2;y=112+dy-size//2
        patch=self.other if case=='F10' else self.b if phase=='revealed' and case=='F09' else self.texture
        if angle:patch=cv.warpAffine(patch,cv.getRotationMatrix2D((18.5,18.5),angle,1.),(38,38),borderValue=60)
        g[y:y+size,x:x+size]=cv.resize(patch,(size,size),interpolation=cv.INTER_AREA)
        d[y:y+size,x:x+size]=depth
        return g,d
