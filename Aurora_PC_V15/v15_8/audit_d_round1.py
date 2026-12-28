"""Read-only D01-D10 live audit, deliberately independent of camera/GUI."""
import csv,json,sys,ast,itertools,math
from collections import Counter
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
import cv2 as cv,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from v15_8.protocol import verify_archive,summarize,check_row,TAGS,CASES,HEADER,versions
from v15_8.bench import Trio,filter_depth
S=ROOT/'runs/20261224_164326_103694_9079380a32_V158_LIVE'
OUT=ROOT/'results/v15_8/D_round1_164326';OUT.mkdir(exist_ok=True,parents=True)

def js(p):return json.loads(p.read_text('utf-8-sig'))
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,rr):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def frames(p,n):
    return np.memmap(p/'frames.bgr',mode='r',dtype='u1').reshape(n,224,416,3),np.memmap(p/'depth.f32',mode='r',dtype='<f4').reshape(n,224,416)
def sources():
    allm=sorted([js(f) for f in S.glob('D*/trial.json') if js(f)['created'][:19]<='2026-12-24T17:03:56'],key=lambda m:m['created']);assert len(allm)==15
    main=[m for m in allm if m['state']=='COMPLETE' and m['trial_id']!='D01_1038400a8b6d'];assert [m['case'] for m in main]==list(CASES)
    return allm,main

def med(v):return round(float(np.median(v)),3) if len(v) else None

def audit(item):
    m,main=item;cv.setNumThreads(1);p=S/m['trial_id'];case=m['case'];n=m['frames'];assert not m['simulated'] and not m['control'] and m['versions']==versions()
    if m['state']=='COMPLETE':
        rr=verify_archive(p,m);assert summarize(rr,m)==m['audit']
    else:
        rr=read(p/'frames.csv');assert len(rr)==m['persisted']==n
        for row in rr:check_row(row)
    ts=np.fromfile(p/'ts.i64',dtype='<i8');im,dep=frames(p,n);ev=m['events'];assert len(rr)==len(ts)==n and min(np.diff(ts))>0
    assert all(int(r['ts_ns'])==t and int(r['frame'])==i and int(r['selection'])==m['selection'] and r['trial_id']==p.name for i,(t,r) in enumerate(zip(ts,rr),1))
    assert [json.loads(v) for v in (p/'events.jsonl').read_text('utf8').splitlines()]==ev and all(ts[v['frame']-1]==v['ts_ns'] for v in ev)
    x,y,b,h=m['roi'];w=b-x;hh=h-y
    with np.load(p/'selection.npz') as a:
        trio=Trio(dict(a),m['roi'],m['selection']);seed=cv.cvtColor(a['bgr'],cv.COLOR_BGR2GRAY)[y:h,x:b];age=round((int(a['ts_ns'])-int(a['selected_ts_ns']))/1e9,3)
    diff=Counter();diag=[];tail=np.median(np.stack([cv.cvtColor(g[y:h,x:b],cv.COLOR_BGR2GRAY) for g in im[-14:]]),axis=0).astype('uint8')
    for i,r in enumerate(rr):
        a=SimpleNamespace(ts=int(ts[i]),raw=im[i],preview_depth=filter_depth(dep[i]),outcomes={});trio.process(a,int(r['skipped_total']))
        for key,v in a.dual.items():
            if key.endswith('_ms'):continue
            val='' if v is None else str(v)
            if r[key]!=val and not (isinstance(v,(float,np.floating)) and r[key] and abs(float(r[key])-v)<1e-5):diff[key]+=1
        patch=dep[i,y:h,x:b];good=patch[(patch>=.25)&(patch<=.65)];g=cv.cvtColor(im[i],cv.COLOR_BGR2GRAY);tail_sim=cv.matchTemplate(g[y:h,x:b],tail,cv.TM_CCOEFF_NORMED)[0,0]
        diag.append(dict(trial=p.name,case=case,frame=i+1,ts_ns=int(ts[i]),s=round(float(r['arrival_s']),3),phase=r['phase'],sim=round(float(r['similarity']),4),tail=round(float(tail_sim),4),fixed_near=round(len(good)/patch.size,4),fixed_z_mm=med(good*1000),**{key:r[key] for key in HEADER if key.endswith(('_state','_reason','_box','_z_m','_candidate_mm','_ms','_probe','_scale','_log_error','_whole','_depth_votes','_hits','_score','_route','_projected_m','_reference_m'))}))
    base=dict(trial=p.name,case=case,group='round1' if main else 'extra' if m['state']=='COMPLETE' else 'review',start=m['created'],status=m['reason'],n=n,events=len(ev),roi=m['roi'],seed_age_s=age,Hz=round((n-1)*1e9/(ts[-1]-ts[0]),3),max_gap_ms=round(float(max(np.diff(ts)))/1e6,3),skip=int(rr[-1]['skipped_total'])-int(rr[0]['skipped_total']),mismatch=sum(diff.values()),details=dict(diff),C_valid10=sum(bool(a['C_z_m']) for a in rr[-10:]),v157_valid10=sum(bool(a['V15.7_z_m']) for a in rr[-10:]),v158_valid10=sum(bool(a['V15.8_z_m']) for a in rr[-10:]))
    if not main:return base,[],[],[],[],[]
    cue=ev[1]['frame'];release=ev[2]['frame'];confirm=m['confirmation_frame'];assert len(ev)==6 and m['planned_s']==(8 if case=='D10' else 3)
    def first(test,min_n=3,start=release):return next((i for i in range(start,n-min_n+1) if all(test(q) for q in range(i,i+min_n))),None)
    low=first(lambda q:diag[q]['fixed_near']<.2,2,cue)
    # Provisional reference: return of a near surface at the original ROI, not identity truth.
    level=.25 if case=='D04' else .65
    if case=='D07':back=first(lambda q:diag[q]['tail']>=.9 and diag[q]['fixed_near']<.05)
    elif case=='D10':back=None
    else:back=first(lambda q:diag[q]['fixed_near']>=level)
    t=lambda j:diag[j]['s'] if j is not None else None
    scene=dict(case=case,cue=cue,release=release,cue_s=round(ev[2]['t_s']-ev[1]['t_s'],3),low_frame=low+1 if low is not None else None,back=back+1 if back is not None else None,back_s=t(back),confirm=confirm,confirm_s=t(confirm-1),post_n=n-confirm,post_s=round((ts[-1]-ts[confirm-1])/1e9,3),baseline_z=med([r['fixed_z_mm'] for r in diag[:cue] if r['fixed_z_mm']]),post_z=med([r['fixed_z_mm'] for r in diag[confirm:] if r['fixed_z_mm']]),min_action_cov=min(a['fixed_near'] for a in diag[cue:release]))
    stats=[];trans=[]
    for k in TAGS:
        key=k+'_';st=[v[key+'state'] for v in rr];locked=np.array([s=='LOCK' for s in st]);z=np.array([bool(a[key+'z_m']) for a in rr]);can=np.array([bool(a[key+'candidate_mm']) for a in rr]);assert not np.any(can&~z)
        loss=first(lambda q:not locked[q],1,cue);start=loss if loss is not None else n;rest=[i for i,r in enumerate(rr) if r[key+'reason'].startswith('restored')];to=first(lambda q:st[q]=='RESELECT',1,cue);end=to if to is not None else n
        event=back if back is not None else cue;v=first(lambda q:locked[q] and z[q],3,event);delay=round((ts[v+2]-ts[event])/1e6,1) if v is not None and back is not None else None
        for state,ix in itertools.groupby(range(n),key=st.__getitem__):
            idx=list(ix);i=idx[0];trans.append(dict(case=case,method=k,state=state,start=i+1,end=idx[-1]+1,seconds=t(i),reason=rr[i][key+'reason'],box=rr[i][key+'box'],n=len(idx),depth=int(z[idx].sum()),candidate=int(can[idx].sum())))
        stats.append(dict(case=case,method=k,first_loss=start+1 if start<n else None,restores=';'.join(str(i+1) for i in rest),restore_reason=';'.join(rr[i][key+'reason'] for i in rest),timeout=to+1 if to is not None else None,active_after_loss=max(0,end-start),active_after_ref=max(0,end-event),lock_after_loss=int(locked[start:].sum()),visual_after_loss=int((locked&~z)[start:].sum()),cand_after_loss=int(can[start:].sum()),ref_n=n-event,ref_lock=int(locked[event:].sum()),ref_z=int(z[event:].sum()),ref_candidates=int(can[event:].sum()),lock3_ms=delay,post_n=n-confirm,post_lock=int(locked[confirm:].sum()),post_z=int(z[confirm:].sum()),post_candidates=int(can[confirm:].sum()),action_n=release-cue,action_lock=int(locked[cue:release].sum()),action_depth=int(z[cue:release].sum()),action_candidates=int(can[cue:release].sum()),reloss=m['audit'][k]['re_losses'],final=st[-1]))
    return base,[scene],stats,trans,diag,[dict(case=case,**a) if 'case' not in a else a for a in ev]

if __name__=='__main__':
    allm,main=sources();groups=[[] for _ in range(6)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for data in pool.map(audit,[(a,a in main) for a in allm]):
            base,*other=data;groups[0].append(base);print(base['trial'],base['group'],base['n'],base['details'],flush=True)
            for dest,part in zip(groups[1:],other):dest.extend(part)
    for name,rr in zip(('inventory','scenes','summary','transitions','frames','events'),groups):write(name+'.csv',rr)
    print('main',len(groups[4]),'all',sum(a['n'] for a in groups[0]),'events',len(groups[5]))
    assert not sum(a['mismatch'] for a in groups[0])
