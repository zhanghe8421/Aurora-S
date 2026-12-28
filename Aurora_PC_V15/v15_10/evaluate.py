"""Replay on frozen inputs; no changes to workbench, archived trials or baseline."""
import csv,sys,json,time,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import cv2 as cv,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from v15_9 import records
from v15_9.protocol import verify_archive,versions,LongSearch
from v15_9.adaptive import Adaptive
from v15_5_console import filter_depth
from v15_5d.stabilizer import Stabilizer
from v15_10.continuity import Continuity
from v15_10.events import Visibility,preflight
OUT=ROOT/'results/v15_10';SESSION=ROOT/'runs/20261225_085742_988368_2e661895a7_V159_LIVE'
read=records.read


def store(name,items):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in items for k in r)));w.writeheader();w.writerows(items)


def inputs():
    src=records.sources()
    for s in src:s['batch']='history'
    for a in records.rows(ROOT/'results/v15_9/round_085742/scene.csv'):
        p=SESSION/a['trial'];m=read(p/'trial.json')
        src.append(dict(key=a['label'],trial=p.name,path=str(p.relative_to(ROOT)),n=m['frames'],proxy=int(a['back90']),confirmed=m['confirmation_frame'],case=m['case'],group='return' if m['case']=='D04' else 'negative',batch='recent'))
    assert len(set(s['trial'] for s in src))==32 and sum(s['n'] for s in src)==10628
    return src


def methods(s):
    out={'V15.9':Adaptive('V15.9'),'V15.10':Continuity()}
    if s['batch']=='recent':
        out.update(coop_only=Continuity(isolate=False,context=False),isolate_only=Continuity(cooperate=False,context=False),no_context=Continuity(context=False))
    if s['group']=='negative':out.update({'V15.9L':LongSearch('V15.9'),'V15.10L':Continuity(extended=True)})
    return out


def replay(s):
    cv.setNumThreads(1);p=ROOT/s['path'];m=read(p/'trial.json');fresh=s['batch']=='recent'
    if fresh:
        assert not m['simulated'];verify_archive(p,m)
        sel,ts,im,depth,live=records.old.load(s)
        with np.load(p/'selection.npz') as seed:sel=(int(seed['ts_ns']),*sel[1:])
    else:sel,ts,im,depth,live=records.load(s)
    n=len(ts);cue=m['events'][1]['frame'];ref=s['proxy']-1;confirm=s['confirmed'];key=dict(batch=s['batch'],trial=p.name,key=s['key'],group=s['group'])
    gray=[cv.cvtColor(b,cv.COLOR_BGR2GRAY) for b in im];z=[filter_depth(b) for b in depth]
    obs=Visibility(sel[-1]);screen,seedz,begz=preflight(sel[2],z[:10],sel[-1])
    for i,t in enumerate(ts):obs.step(i+1,int(t),gray[i],z[i])
    event=dict(**key,check=screen,initial_m=seedz,start_m=begz,missing=obs.lost,visible=obs.back,reference=ref+1,confirm=confirm,marker_lag_s=round((ts[confirm-1]-ts[obs.back-1])*1.e-9,3) if obs.back else None)
    summary=[];detail=[]
    for name,model in methods(s).items():
        model.select(*sel);flt=Stabilizer('D7');rr=[];terminal=False;routes=[]
        for i,t in enumerate(ts):
            tic=time.perf_counter_ns();e=model.update(int(t),gray[i],z[i]);ms=(time.perf_counter_ns()-tic)/1.e6
            f=flt.update(int(t)/1e9,None if e.depth_m is None else e.depth_m*1000,e.box,e.state=='LOCK',9,m['selection'])
            mm=f.mm if f.state=='OUTPUT' else None
            if terminal:assert e.state=='RESELECT'
            terminal=e.state=='RESELECT'
            if e.state!='LOCK':assert e.box is None and e.depth_m is None and mm is None
            if e.depth_m is None:assert mm is None
            if fresh and name in ('V15.9','V15.9L'):
                for k,v in dict(state=e.state,reason=e.reason,box=e.box,z_m=e.depth_m,candidate_mm=mm,hits=e.confirmations).items():
                    assert live[i][name+'_'+k]==('' if v is None else str(v)),(key,i,k,v)
            diag=model.diag;route=diag.get('route');routes.append(route)
            if e.reason.startswith('restored'):
                assert e.depth_m and min(e.votes,e.depth_votes)>=3 and e.confirmations>=4 and t>=model.cooldown_until
                if name in ('isolate_only','V15.10','V15.10L'):assert route and len(set(routes[-4:]))==1,(key,name,i,routes[-4:])
            rr.append(dict(**key,method=name,frame=i+1,state=e.state,reason=e.reason,box=e.box,z=e.depth_m,candidate=mm,ap=e.votes,dv=e.depth_votes,hits=e.confirmations,route=route,support=diag.get('support'),handover=diag.get('handover',0),peer=diag.get('peer'),ring_corr=diag.get('ring_corr'),score=diag.get('inner_score'),ms=round(ms,4)))
        locks=np.array([a['state']=='LOCK' for a in rr]);meas=np.array([a['z'] is not None for a in rr]);cans=np.array([a['candidate'] is not None for a in rr]);times=[a['ms'] for a in rr]
        lost=next((i for i in range(cue,n) if not locks[i]),n);re=[i for i,a in enumerate(rr) if a['reason'].startswith('restored')];back=next((i for i in re if i>=lost),n);tail=next((i for i,x in enumerate(locks[ref:][::-1]) if not x),n-ref)
        idx=[i for i in range(confirm,n) if rr[i]['state'] in ('SEARCH','VERIFY','CONFIRM')]
        span=round((ts[idx[-1]]-ts[idx[0]])*1.e-9,5) if idx else 0.
        summary.append(dict(**key,method=name,n=n,loss=lost+1 if lost<n else None,restores=';'.join(str(i+1) for i in re),reloss=int(sum(locks[lost:-1]&~locks[lost+1:])),after_loss_lock=int(locks[lost:].sum()),after_loss_can=int(cans[lost:].sum()),ref_n=n-ref,ref_lock=int(locks[ref:].sum()),ref_can=int(cans[ref:].sum()),ref_z=int(meas[ref:].sum()),early=int(locks[lost:ref].sum()),post_n=n-confirm,post_lock=int(locks[confirm:].sum()),post_candidate=int(cans[confirm:].sum()),post_search_s=span,restored_n=n-back,restored_lock=int(locks[back:].sum()),stable=int(tail>=3 and ts[-1]-ts[n-tail]>=2e9 and meas[-1] and any(locks[k:k+3].all() and meas[k:k+3].all() for k in range(ref,n-2))),handover=sum(a['handover'] for a in rr),median_ms=round(float(np.median(times)),3),p95_ms=round(float(np.percentile(times,95)),3),end=rr[-1]['state']))
        if fresh or any(a['handover'] for a in rr):detail.extend(rr)
    return summary,detail,event


def aborted():
    for a in records.rows(ROOT/'results/v15_9/round_085742/archives.csv'):
        if a['reason']!='BASELINE_LOST':continue
        p=SESSION/a['trial'];m=read(p/'trial.json');d=np.memmap(p/'depth.f32','<f4','r').reshape(-1,224,416)
        with np.load(p/'selection.npz') as sel:screen,start,beg=preflight(sel['z_m'],[filter_depth(q) for q in d[:10]],m['roi'])
        yield dict(batch='prep',group='prep',trial=p.name,key=a['label'],check=screen,initial_m=start,start_m=beg)


def main():
    OUT.mkdir(parents=True,exist_ok=True);ver=versions();src=inputs();sm=[];detail=[];events=[]
    with ProcessPoolExecutor(max_workers=5) as pool:
        for a,b,c in pool.map(replay,src):sm+=a;detail+=b;events.append(c)
    events.extend(aborted());assert versions()==ver
    for name in ['continuity.py','events.py','evaluate.py']:ver['v15_10/'+name]=hashlib.sha256((ROOT/'v15_10'/name).read_bytes()).hexdigest()
    store('versions.csv',[dict(file=k,sha256=v) for k,v in ver.items()]);store('sources.csv',src);store('trials.csv',sm);store('decisions.csv',detail);store('events.csv',events)
    for r in sm:
        if r['batch']=='recent' or r['handover']:print(r['key'],r['method'],r['restores'],r['reloss'],r['restored_lock'],r['restored_n'],r['handover'],r['post_search_s'])
    print('PASS',len(src),sum(x['n'] for x in src),len(sm),len(detail))
if __name__=='__main__':main()
