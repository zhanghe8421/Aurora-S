"""One physical or simulated producer. Each committed frame is shared by all observers."""
from collections import deque
import json, math, shutil, time, uuid
from types import SimpleNamespace
import cv2 as cv
import numpy as np
from fusion import AB, Config, device, geometry, Guard, now
from stream import Session
from v15_5_console import filter_depth
from v15_5d.stabilizer import Stabilizer
from v15_9.bench import Bench as BaseBench
from v15_10.events import Visibility, preflight
from v15_12.protocol import (BUILD,CASES,EXTRA,HEADER,NAMES,TAGS,NEW,Trial,check_models,
                            check_row,make_models,require,save,versions,duration)


def regions(model,e):
    if not e.box:return ()
    f=model.factor;x,y=e.box[:2]
    tiles=model.panels.get(f) or [(c.x,c.y,c.image) for c in model.bank[f][2]]
    return tuple((x+u,y+v,x+u+len(k),y+v+len(k)) for u,v,k in tiles)


def foreground_mask(z,roi,z0):
    if z0 is None or not roi:return None
    x,y,r,b=roi;cx,cy=(x+r)//2,(y+b)//2
    k=min(6,(b-y)//4,(r-x)//4)
    mask=((z>=.25)&(z<=3.)&(abs(z-z0)<=max(.035,.10*z0))).astype(np.uint8)
    _,labels=cv.connectedComponents(mask,connectivity=8)
    center=labels[cy-k:cy+k,cx-k:cx+k];counts=np.bincount(center.ravel());counts[0]=0
    if counts.max()<.55*center.size:return None
    return labels==counts.argmax()


class Trio:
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
        self.seed_cores=regions(self.models[NEW],SimpleNamespace(box=self.corrected))
        self.mask=foreground_mask(self.selected_z,self.roi,self.profile['plane_m'])

    def process(self,a,skips,preview=False):
        start=now();g=cv.cvtColor(a.raw,cv.COLOR_BGR2GRAY);g.flags.writeable=False;self.indices+=1
        require(self.intrinsics==geometry.validate(a.cal,a.preview_depth.shape),'运行期间标定变动，请重新选框')
        if preview:
            self.recent.append(a.preview_depth)
            if len(self.recent)==10:self.check=preflight(self.selected_z,self.recent,self.corrected)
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
                l,t,r,b=e.box;left,top,right,bottom=self.corrected if k==NEW else self.roi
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
        row.update({NEW+'_'+key:top.diag.get(key) for key in EXTRA});row['pair_ms']=round((now()-start)*1000,4)
        a.dual=row;check_row(dict(trial_id='preview',frame=self.indices,ts_ns=a.ts,arrival_s=0,phase='preview',**row))


class Bench(BaseBench):
    def __init__(self,*,live=False,source=None):
        require((live and source is None) or (not live and source is not None),'请选择实物或模拟输入')
        self.extended=False;self.simulated=not live;self.versions=versions();check_models(make_models(),False)
        self.active=self.finished=self.trio=self.initial=self.roi=None
        self.generation=self.ready=0;self.last_input=None;self.finish_error=''
        tag=uuid.uuid4().hex[:10]+('_V1512_SIM' if self.simulated else '_V1512_LIVE')
        Session.__init__(self,'192.168.11.1' if live else 'SIM',Config(),tag,source=device.capture if live else source)

    def select_box(self,frame,roi,extended=False):
        a,_,ep=frame
        with self.cv:
            require(not self.active and ep==self.epoch and self.view()[0] is not None,'录制中或连接中断')
            seed=dict(ts_ns=self.last[0].ts,bgr=a.raw.copy(),z_m=a.preview_depth.copy(),selected_ts_ns=a.ts)
            self.clear()  # Invalid re-selection must not silently keep the old target.
            trio=Trio(seed,roi,self.generation+1,a.cal,extended)
            self.initial=seed;self.trio=trio;self.generation+=1;self.roi=tuple(roi);self.extended=extended

    def begin(self,case,seconds=3):
        require(case in CASES and seconds in (.5,1,2,3,4,5),'试验类型或时间无效')
        require(versions()==self.versions,'代码变动，请退出后重启')
        require(shutil.disk_usage(self.path).free>=2*1024**3,'至少保留 2 GB 空间')
        with self.cv:
            require(not self.active and self.trio and self.ready>=10 and self.view()[0],'V15.11 尚未稳定锁定')
            require(self.extended==(case=='E07'),'搜索配置变动，请重选目标')
            require(self.trio.check[0]=='READY','选框深度与实时画面不符，重新框选')
            check_models(self.trio.models,self.extended);a=self.last[0]
            check_row(dict(trial_id='preflight',frame=1,ts_ns=a.ts,arrival_s=0,phase='preflight',**a.dual))
            seed=dict(self.initial,ts_ns=a.ts);trio=Trio(seed,self.roi,self.generation,a.cal,self.extended)
            require(trio.profile==self.trio.profile and trio.errors==self.trio.errors,'初始化不可重复')
            trial=Trial(self,case,duration(case,seconds),seed)
            self.trio=trio;self.active=trial;self.ready=0;self.revision+=1;self.slot=None
            return trial

    def process(self):
        session=dict(build=BUILD,algorithms=NAMES,versions=self.versions,simulated=self.simulated,control=False,
                     header=HEADER,start=self.start_time,mode='V1512_SIM' if self.simulated else 'V1512_LIVE')
        try:
            save(self.path/'session.json',session)
            while not self.stop.is_set():
                with self.cv:
                    self.cv.wait_for(lambda:self.stop.is_set() or self.slot is not None)
                    if self.stop.is_set():break
                    pair,at,epoch=self.slot;self.slot=None;rev=self.revision;trio=self.trio;preview=self.active is None;skips=self.counts['skipped']
                ts,rgb,z,cal,arrival=pair;geometry.validate(cal,z.shape)
                require(z.shape==rgb.shape[:2] and rgb.dtype==np.uint8 and z.dtype==np.float32,'图像和深度格式错误')
                raw=cv.cvtColor(rgb,cv.COLOR_GRAY2BGR if rgb.ndim==2 else cv.COLOR_RGB2BGR)
                a=SimpleNamespace(ts=int(ts),raw=raw,original_z=z,preview_depth=filter_depth(z),dual={},outcomes={},cal=cal)
                a.preview_depth.flags.writeable=False
                if trio:trio.process(a,skips,preview)
                with self.cv:
                    if self.stop.is_set() or rev!=self.revision or epoch!=self.epoch:continue
                    good=trio and a.dual[NEW+'_level']=='SPACE'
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
    """Synthetic image and depth pairs, deliberately disconnected from the SDK."""
    def __init__(self):
        self.hold=False;self.cal=json.loads((AB/'demo_calibration.json').read_text('utf-8-sig'))['depth_calib']
        rng=np.random.default_rng(1512);self.texture=rng.integers(15,240,(38,38),dtype=np.uint8)
        self.other=rng.integers(20,235,(38,38),dtype=np.uint8);self.b=self.texture.copy();self.b[:,::2]=self.other[:,::2]
        self.prepare('E01')

    def prepare(self,case):self.config=(case,'seed',now())
    def act(self,case):self.config=(case,'action',now())
    def reveal(self,case):self.config=(case,'revealed',now())

    @staticmethod
    def roi(case):
        return {'E02':(181,85,235,139),'E03':(189,90,233,134),'E04':(198,102,218,122)}.get(case,(189,93,227,131))

    def pair(self):
        case,phase,when=self.config
        g=np.full((224,416),60,np.uint8);d=np.zeros(g.shape,np.float32)
        if phase=='action' and case not in ('E01','E08'):return g,d
        scale=1.;dx=0;depth=.30 if case=='E05' else .40
        if phase=='revealed':
            if case=='E05':scale=.75;depth=.40
            if case=='E06':scale=4/3;depth=.30
        if case=='E08' and phase=='action':dx=round(160*math.sin(math.pi*min(1.,(now()-when)/12))**2)
        size=round(38*scale);x=208+dx-size//2;y=112-size//2
        patch=self.other if case=='E09' else self.b if phase=='revealed' and case=='E07' else self.texture
        g[y:y+size,x:x+size]=cv.resize(patch,(size,size),interpolation=cv.INTER_AREA if scale<1 else cv.INTER_LINEAR)
        d[y:y+size,x:x+size]=depth
        if case in ('E02','E03'):
            # Irregular surface support around the border of a textured patch.
            d[91:134,189:228]=depth;d[91:100,189:192]=0;d[91:100,225:228]=0
            d[116:134,189:191]=0;d[116:134,226:228]=0
        return g,d

    def __call__(self,ip,stop,emit):
        require(ip=='SIM','模拟输入禁止连接设备');emit('device','SIM');emit('calibration',self.cal)
        while not stop.wait(.069):
            if not self.hold:emit('aligned',(time.monotonic_ns(),*self.pair(),self.cal))
