"""Offline paired evaluations. Scenes and operator labels are used only for scoring."""
from pathlib import Path
import csv,sys,hashlib,time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import cv2 as cv,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from v15_10.evaluate import inputs,read,records,verify_archive,Continuity,filter_depth,Stabilizer,versions
from v15_10.challenge import sample
from v15_11.foreground import Foreground
OUT=ROOT/'results/v15_11'
BASE='V15.10';NEW='V15.11';ABL='roi_only'

def store(name,data):
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in data for k in r)));w.writeheader();w.writerows(data)

def variants(s):
    yield 'original',0,0,0,0
    if s['batch']!='recent':return
    for k in [2,4]:
        for tag,dx,dy,dw in [('L',-k,0,0),('R',k,0,0),('U',0,-k,0),('D',0,k,0),('small',0,0,-k),('large',0,0,k)]:
            yield tag,k,dx,dy,dw

def observe(model,frames,ts,selection,cue,ref,confirm,negative):
    obs=[];terminal=False;flt=Stabilizer('D7');routes=[]
    for i,((g,z),t) in enumerate(zip(frames,ts)):
        start=time.perf_counter_ns();e=model.update(int(t),g,z);ms=(time.perf_counter_ns()-start)/1e6;di=model.diag
        f=flt.update(int(t)/1e9,None if e.depth_m is None else e.depth_m*1000,e.box,e.state=='LOCK',9,selection)
        candidate=f.mm if f.state=='OUTPUT' else None
        if terminal:assert e.state=='RESELECT'
        terminal=e.state=='RESELECT';routes.append(di.get('route'))
        if e.state!='LOCK':assert e.box is None and e.depth_m is None and candidate is None
        if e.depth_m is None:assert candidate is None
        if e.reason.startswith('restored'):
            assert e.depth_m and min(e.votes,e.depth_votes)>=3 and e.confirmations>=4 and t>=model.cooldown_until
            assert len(routes)>=4 and routes[-1] and len(set(routes[-4:]))==1
            if isinstance(model,Foreground) and model.competition and model.selection['action']!='keep':assert di['competition']=='supported'
        obs.append(dict(frame=i+1,state=e.state,reason=e.reason,box=e.box,depth=e.depth_m,candidate=candidate,ap=e.votes,dv=e.depth_votes,hits=e.confirmations,route=routes[-1],ms=round(ms,4),**{k:di.get(k) for k in ['tile_votes','tile_depth','tile_score','rival','competition','handover']}))
    n=len(ts);lock=np.array([x['state']=='LOCK' for x in obs]);zok=np.array([x['depth'] is not None for x in obs]);can=np.array([x['candidate'] is not None for x in obs])
    lost=next((i for i in range(cue,n) if not lock[i]),n);re=[i for i,x in enumerate(obs) if x['reason'].startswith('restored') and i>lost];first=re[0] if re else n
    init=all(lock[cue-10:cue]);bad=negative and (lost==n or any(lock[lost:]) or any(can[lost:]))
    status='BAD_START' if not init else ('RISK' if bad else 'ABSENT') if negative else 'NO_RETURN' if not re or not lock[-1] else 'BREAK' if not all(lock[first:]) else 'CONTINUOUS'
    if not negative and lost==n:status='NO_LOSS'
    active=[i for i in range(confirm,n) if obs[i]['state'] in ('SEARCH','VERIFY','CONFIRM')]
    span=(int(ts[active[-1]])-int(ts[active[0]]))/1e9 if active else 0
    tail=next((i for i,x in enumerate(lock[ref:][::-1]) if not x),n-ref)
    timing=[x['ms'] for x in obs]
    return dict(status=status,first=first+1 if re else None,loss=lost+1 if lost<n else None,stable=int(tail>=3 and ts[-1]-ts[n-tail]>=2e9 and zok[-1] and any(all(lock[i:i+3]&zok[i:i+3]) for i in range(ref,n-2))),re_losses=int(sum(lock[lost:-1]&~lock[lost+1:])),after_n=n-first,after_lock=int(lock[first:].sum()),after_loss_lock=int(lock[lost:].sum()),after_loss_can=int(can[lost:].sum()),early=int(lock[lost:ref].sum()),ref_n=n-ref,ref_lock=int(lock[ref:].sum()),ref_can=int(can[ref:].sum()),ref_z=int(zok[ref:].sum()),post_n=n-confirm,post_lock=int(lock[confirm:].sum()),post_can=int(can[confirm:].sum()),post_search_s=span,risk=int(bad),veto=sum(x['competition'] in ('ambiguous','insufficient') for x in obs),median_ms=round(float(np.median(timing)),3),p95_ms=round(float(np.percentile(timing,95)),3)),obs

def job(args):
    s,sub=args;cv.setNumThreads(1);p=ROOT/s['path'];m=read(p/'trial.json');negative=s['group']=='negative';recent=s['batch']=='recent'
    if recent:
        verify_archive(p,m);sel,ts,im,d=sample(s)
    else:sel,ts,im,d,_=records.load(s)
    frames=[(cv.cvtColor(a,cv.COLOR_BGR2GRAY),filter_depth(b)) for a,b in zip(im,d)]
    summary=[];detail=[];cache={};x,y,r,b=sel[-1]
    for variant,k,dx,dy,dw in sub:
        box=x+dx-dw,y+dy-dw,r+dx+dw,b+dy+dw
        for method in [BASE,NEW,ABL]:
            if method==ABL and not (recent or s['case']=='D04'):continue
            # Long shadows only on negative clips, for both versions. Operators
            # and cue frames are never passed into the model.
            model=Continuity(extended=negative) if method==BASE else Foreground(competition=method==NEW,extended=negative)
            row=dict(key=s['key'],trial=p.name,batch=s['batch'],group=s['group'],variant=variant,offset=k,method=method,extended=int(negative),requested=box,n=len(ts))
            try:model.select(*sel[:3],box)
            except ValueError as err:
                summary.append(dict(**row,status='INVALID',error=str(err)));continue
            if method!=BASE:row.update(model.selection)
            else:row.update(selected=box,action='original')
            # Only re-use within the same recording, exact same initialized
            # tracking geometry and veto policy. No results enter selection.
            policy=method==NEW and row['action']!='keep';key=(row['selected'],policy,method if k==0 else '')
            if key not in cache:
                metrics,obs=observe(model,frames,ts,m['selection'],m['events'][1]['frame'],s['proxy']-1,s['confirmed'],negative)
                cache[key]=(metrics,obs)
            metrics,obs=cache[key];summary.append(dict(**row,**metrics))
            if (k==0 and (recent or s['case']=='D04')) or (k==2 and variant=='R' and s['key']=='D04-2') or (k==4 and variant=='R' and s['key']=='D08'):
                detail.extend(dict(key=s['key'],method=method,variant=variant,**a) for a in obs)
    return summary,detail

def main():
    src=inputs();ver=versions();assert len(src)==32 and sum(a['n'] for a in src)==10628
    jobs=[]
    for s in src:
        vs=list(variants(s));jobs.extend((s,[q for q in vs if q[1]==k]) for k in sorted(set(q[1] for q in vs)))
    rows=[];detail=[]
    with ProcessPoolExecutor(max_workers=5) as pool:
        for sm,de in pool.map(job,jobs):rows+=sm;detail+=de
    assert ver==versions()
    for f in ['v15_10/continuity.py','v15_10/events.py','v15_11/foreground.py','v15_11/evaluate.py']:ver[f]=hashlib.sha256((ROOT/f).read_bytes()).hexdigest()
    store('trials',rows);store('decisions',detail);store('sources',src);store('versions',[dict(file=k,sha256=v) for k,v in ver.items()])
    prior={(r['trial'],r['variant']):r for r in records.rows(ROOT/'results/v15_10/roi_check.csv') if r['method']==BASE}
    for r in rows:
        if r['method']==BASE and r['offset']==2:
            a=prior[r['trial'],r['variant']];assert r['status']==a['status'] and str(r.get('ref_lock',''))==a['ref_lock'],(r,a)
    for k in (0,2,4):print(k,Counter((r['group'],r['method'],r['status']) for r in rows if r['batch']=='recent' and r['offset']==k))
    print('risks',[(a['key'],a['variant'],a['method']) for a in rows if a.get('risk')]);print('PASS',len(rows),len(detail))
if __name__=='__main__':main()
