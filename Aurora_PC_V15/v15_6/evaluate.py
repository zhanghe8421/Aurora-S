"""Independent fixed-ROI and full-frame tests, synthetic fixtures, no SDK calls."""
from pathlib import Path
import sys,time,json,csv,math,statistics,itertools
from collections import Counter
import cv2 as cv
import numpy as np
from dataclasses import asdict,replace
from recovery import Recovery,Options,Estimate
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from fusion import Config
from v15_4_tank import TankFusion
from v15_5_console import filter_depth
from v15_5d.stabilizer import Stabilizer
F06=ROOT/'runs/20261223_164838_188404_F06_LIVE';F02=ROOT/'runs/20261223_163329_066276_V155F_F02_1_40cm'
OUT=ROOT/'results/v15_6';OUT.mkdir(exist_ok=True)
variants={'scale':Options(multiscale=True),'scale_2s':Options(multiscale=True,adaptive=False),'full':Options(),'overlap':Options(disjoint=False),'single':Options(multi=False),'no_z_gate':Options(depth=False),'fixed_2s':Options(adaptive=False),'no_rival':Options(compete=False),'one_frame':Options(frames=1)}

def read(p):return json.loads(p.read_text('utf-8-sig'))
def csvread(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(file,rows):
    with (OUT/file).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def save(file,obj): (OUT/file).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False,default=lambda v:v.item()),'utf8')
def first(mask,k=3):return next((i for i in range(len(mask)-k+1) if all(mask[i:i+k])),None)
def iou(a,b):
    if a is None or b is None:return 0.
    x,y,r,d=a;u,v,j,k=b;s=max(0,min(r,j)-max(x,u))*max(0,min(d,k)-max(y,v));return s/((r-x)*(d-y)+(j-u)*(k-v)-s)
def record(seq,tag,ts,es,trace,origin=None):
    for i,(stamp,e) in enumerate(zip(ts,es)):
        assert e.state=='LOCK' or (e.box is None and e.depth_m is None)
        trace.append(dict(seq=seq,method=tag,frame=i+1,ts_ns=int(stamp),t=float((stamp-(ts[0] if origin is None else origin))/1e9),**asdict(e)))

def run(ts,gray,z,box,opts,scale_time=False):
    f=Recovery(opts);t0=time.perf_counter_ns();cores=f.select(int(ts[0]),gray[0],z[0],box);init=(time.perf_counter_ns()-t0)/1e6
    output=[Estimate('INIT','selection')];ms=[]
    for i in range(1,len(ts)):
        before=time.perf_counter_ns();est=f.update(int(ts[i]),gray[i],z[i]);ms.append((time.perf_counter_ns()-before)/1e6);output.append(est)
    return output,cores,init,ms

def baseline(ts,ims,z,box,cal):
    f=TankFusion();cfg=Config();out=[]
    try:
        for i,stamp in enumerate(ts):
            a=f.step((int(stamp),ims[i],filter_depth(z[i]),cal),cfg)
            if not i:f.select(a,box);out.append(Estimate('INIT','selection'));continue
            out.append(Estimate(a.state,'V155',tuple(a.box) if a.box else None,a.m['z_m'] if a.box and a.m['valid'] else None))
    finally:f.close()
    return out

def annotation():
    # Compare at the recorded selection location ONLY. Image outside this crop is unknown.
    a=np.load(F02/'fixed_roi.npz');meta=read(F02/'F02.json');ids=np.where((a['ts_ns']>=meta['select_ts'])&(a['ts_ns']<=meta['end_ts']))[0];ts=a['ts_ns'][ids];g=a['gray'][ids];z=a['z_m'][ids];t=(ts-meta['start_ts'])/1e9
    ann=read(ROOT/'results/v15_5f/F06/F02_1_annotation.json');start=ann['first_search_s'];visible=ann['first_visible_proxy_s'];results=[];trace=[]
    for tag,opt in variants.items():
        es,cores,_,_=run(ts,g,z,(0,0,24,22),opt);record('F02',tag,ts,es,trace,meta['start_ts'])
        lock=np.array([e.state=='LOCK' for e in es]);firstback=first((t>=visible-1e-7)&lock);early=(t>=start-1e-7)&(t<visible-1e-7)
        res=dict(variant=tag,first_loss_s=next((float(t[i]) for i,e in enumerate(es) if i and e.state!='LOCK'),None),
            before_loss_unlocked=int(np.sum((t>=0)&(t<start-1e-7)&~lock)),during_low_lock=int(sum(early&lock)),first_post_return_lock_s=next((float(t[i]) for i in range(len(es)) if t[i]>=visible and lock[i]),None),confirmed3_s=float(t[firstback+2]) if firstback is not None else None,
            lag_ms=float((t[firstback+2]-visible)*1e3) if firstback is not None else None,post_lock=int(sum((t>=visible-1e-7)&lock)),post_n=int(sum(t>=visible-1e-7)),last_state=es[-1].state)
        print('F02',res);results.append(res)
    write('F02_fixed_crop.csv',results);write('F02_timeline.csv',trace)

def trials():
    meta=read(F06/'session.json');cal=meta['calibration'];results=[];trace=[];locations={};timings=[];scaletimes=[];sources=[]
    for j,p in enumerate(sorted(F06.glob('occlusion_*/raw.npz')),1):
        case=f'T{j:02d}';plan=read(p.parent/'plan.json');orig=read(p.parent/'trial.json');events=csvread(p.parent/'events.csv')
        with np.load(p) as data:ts,ims,z,t=(data[k] for k in ('ts_ns','rgb','z_m','arrival_s'))
        assert all(np.diff(ts)>0) and len(ts)==len(events)==len(ims)==len(z) and not plan['simulated']
        assert all(int(e['ts_ns'])==stamp for e,stamp in zip(events,ts))
        g=[cv.cvtColor(im,cv.COLOR_RGB2GRAY) if im.ndim==3 else im for im in ims];box=tuple(plan['roi']);target=(210,54,234,76)
        # Freeze the previous post-hoc evaluation windows across every variant before comparing.
        old=read(ROOT/'results/v15_5f/F06'/F06.name/'replay'/p.parent.name/'trial.json');valid=old['result']=='RECOVERED';on=old['appearance_on_s'];off=old['appearance_back_s'];
        sources.append(dict(case=case,path=str(p.relative_to(ROOT)),n=len(ts),live=orig['result'],original_roi=box,aborted=bool(plan.get('abort')),posthoc_eval=valid,on=on,off=off))
        ref=np.median([im[54:76,210:234] for im in g[:12]],axis=0).astype('uint8');vis=np.array([cv.matchTemplate(im[54:76,210:234],ref,cv.TM_CCOEFF_NORMED)[0,0] for im in g]);
        for tag in ('legacy_user','legacy_small',*variants):
            if tag.startswith('legacy'):es=baseline(ts,ims,z,box if tag=='legacy_user' else target,cal);core_count=None
            else:
                es,cores,init,ms=run(ts,g,z,box,variants[tag]);core_count=len(cores)
                if tag=='scale':scaletimes.extend(ms)
                if tag=='full':
                    timings.extend(ms);locations[case]=dict(roi=box,cores=[(box[0]+c.x,box[1]+c.y,c.image.shape[0],c.initial_z) for c in cores],init_ms=init)
            record(case,tag,ts,es,trace)
            usable=np.array([e.state=='LOCK' and e.box is not None for e in es]);depth=np.array([e.depth_m is not None for e in es]);hit=np.array([iou(e.box,box if tag!='legacy_small' else target)>=.6 for e in es]);
            filtered=Stabilizer('D7');candidates=[]
            for i,e in enumerate(es):
                d=filtered.update(int(ts[i])/1e9,e.depth_m*1000 if e.depth_m is not None else None,e.box,e.state=='LOCK');candidates.append(d.state=='OUTPUT')
            candidates=np.array(candidates);res=dict(case=case,method=tag,n=len(ts)-1,init_cores=core_count,locks=int(usable.sum()),depth_outputs=int(depth.sum()),candidate_outputs=int(candidates.sum()),before_unlocked=int(sum((np.arange(len(t))>0)&(t<2.5)&~usable)),eligible=valid)
            if valid:
                during=(t>=on)&(t<off);after=(t>=off);confirmed=after&hit&usable&(vis>=.9);ix=first(confirmed);iz=first(confirmed&candidates);lost=bool(np.any(during&~usable));
                res.update(lost=lost,low_texture_outputs=int(sum(during&(vis<.55)&usable)),low_depth_candidates=int(sum(during&(vis<.55)&candidates)),post_frames=int(sum(after)),post_aligned=int(sum(confirmed)),outcome=('recovered' if lost else 'kept') if ix is not None else 'failed',confirm_ms=round((t[ix+2]-off)*1e3,3) if ix is not None else None,depth_confirm_ms=round((t[iz+2]-off)*1e3,3) if iz is not None else None)
            else:res.update(lost=None,low_texture_outputs=None,low_depth_candidates=None,post_frames=None,post_aligned=None,outcome='not_scored',confirm_ms=None,depth_confirm_ms=None)
            results.append(res)
    write('sources.csv',sources);write('F06_comparison.csv',results);write('F06_timeline.csv',trace);save('cores.json',locations);save('timing.json',dict(n=len(timings),scale_median_ms=float(np.median(scaletimes)),scale_p95_ms=float(np.percentile(scaletimes,95)),median_ms=float(np.median(timings)),p95_ms=float(np.percentile(timings,95)),max_ms=max(timings)))
    for tag in ('legacy_user','legacy_small',*variants):print(tag,[(r['case'],r['outcome'],r['confirm_ms'],r['depth_confirm_ms'],r['low_texture_outputs']) for r in results if r['method']==tag and r['eligible']]);
if __name__=='__main__':annotation();trials()
