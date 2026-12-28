"""Regression against existing camera archives and offline V15.11 predictions."""
import sys,csv
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v15_12.bench import Trio,filter_depth,device,cv,np
from v15_12.protocol import BUILD,ROOT,TAGS,NEW,save,versions
from v15_11.evaluate import inputs,records,sample,read

OUT=ROOT/'results/v15_12'

def replay(s,variant):
    m=read(ROOT/s['path']/'trial.json');assert not m['simulated']
    sel,ts,im,d=sample(s);roi=tuple(sel[-1]);extended=s['group']=='negative'
    with np.load(ROOT/s['path']/'selection.npz') as a:seed=dict(a)
    if variant=='R':roi=tuple(a+(2 if i%2==0 else 0) for i,a in enumerate(roi))
    if variant=='small':roi=tuple(a+(2 if i<2 else -2) for i,a in enumerate(roi))
    engine=Trio(seed,roi,m['selection'],m['calibration'],extended);logs=[]
    for i,t in enumerate(ts):
        frame=SimpleNamespace(ts=int(t),raw=im[i],preview_depth=filter_depth(d[i]),outcomes={},cal=m['calibration'])
        engine.process(frame,0);logs.append(frame.dual)
    expected=[r for r in records.rows(ROOT/'results/v15_11/trials.csv') if r['trial']==s['trial'] and r['variant']==variant and r['offset']==('0' if variant=='original' else '2')]
    result={};cue=m['events'][1]['frame']
    for k in TAGS:
        lost=next((i for i in range(cue,len(logs)) if logs[i][k+'_state']!='LOCK'),len(logs))
        restored=[j+1 for j,r in enumerate(logs) if j>lost and r[k+'_reason'].startswith('restored')]
        post=logs[m['confirmation_frame']:]
        a=dict(first=restored[0] if restored else None,post_lock=sum(r[k+'_state']=='LOCK' for r in post),post_can=sum(r[k+'_candidate_mm'] is not None for r in post),end=logs[-1][k+'_state'])
        if k in ('V15.10',NEW):
            old,=[r for r in expected if r['method']==k]
            if old['status']=='INVALID':assert k in engine.errors and a['end']=='UNAVAILABLE'
            else:
                for key in ('first','post_lock','post_can'):assert (str(a[key]) if a[key] is not None else '')==old[key],(s['key'],k,key,a,old)
        result[k]=a
    if variant=='small':assert TAGS[0] in engine.errors and TAGS[1] in engine.errors and NEW not in engine.errors
    print(s['key'],variant,len(ts),result,flush=True)
    return dict(scene=s['key'],variant=variant,trial=s['trial'],source=s['path'],n=len(ts),extended=extended,manual=roi,profile=engine.profile,errors=engine.errors,results=result)

if __name__=='__main__':
    cv.setNumThreads(1);src=inputs();old=next(s for s in src if s['key']=='D03');recent=src[-5:]
    with patch.object(device,'capture',side_effect=AssertionError('no camera')) as cam,patch.object(device,'bind',side_effect=AssertionError('no SDK')) as sdk:
        results=[replay(s,'original') for s in [old,*recent]]
        results += [replay(recent[1],'R'),replay(recent[-1],'small')]
        cam.assert_not_called();sdk.assert_not_called()
    OUT.mkdir(exist_ok=True,parents=True);save(OUT/'history.json',dict(build=BUILD,versions=versions(),trials=results));print('PASS history',sum(a['n'] for a in results[:6]))
