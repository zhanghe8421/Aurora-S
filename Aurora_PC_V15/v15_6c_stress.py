from pathlib import Path
import sys,time,json,csv
import numpy as np
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'v15_6'))
from stress import cases,iou
from v15_6c.paired import run,write,OUT
from v15_6c.recovery import tracker
results=[]
for name,ts,g,z,box,gt in cases():
    for m in 'BC':
        res=run(m,ts,g,z,box);bad=ok=0;absent=0
        for r,target in zip(res,gt[1:]):
            if target is None:absent+=1
            if r['box']:
                if target is None or iou(r['box'],target)<.6:bad+=1
                else:ok+=1
        results.append(dict(case=name,method=m,n=len(res),absent=absent,aligned=ok,wrong_lock=bad,pause=len(res)-ok-bad,restored=sum(r['reason']=='restored' for r in res),last=res[-1]['state']))
    print(name,[(v['aligned'],v['wrong_lock'],v['last']) for v in results[-2:]],flush=True)
write('stress.csv',results)
for r in results:
    if r['case'] in ('absent','clone_far','two_tied','brief_clone'):assert not r['wrong_lock'],r
    if r['case']=='clone_same':assert r['wrong_lock']>0,r
    if r['case']=='back7':assert r['last']=='RESELECT'
# Forced depth contradiction followed by return. Confirm no release inside cooldown.
_,ts,g,z,box,_=next(cases());test=[]
for k in 'BC':
    model=tracker(k);model.select(int(ts[0]),g[0],z[0],box);until=0
    for i in range(1,50):
        depth=z[i].copy()
        if 15<=i<=18:depth[depth>0]+=.2
        r=model.update(int(ts[i]),g[i],depth)
        if i==18:until=model.cooldown_until;assert until>ts[i]
        if i>18 and ts[i]<until:assert r.box is None and r.depth_m is None
        if r.reason=='restored':
            assert ts[i]>=until and r.confirmations>=4 and min(r.votes,r.depth_votes)>=3
            test.append(dict(method=k,frame=i,cooldown_until=until,restore_ns=int(ts[i])));break
assert len(test)==2 and test[1]['frame']<test[0]['frame'];print(test);write('cooldown.csv',test)
