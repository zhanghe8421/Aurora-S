"""Counterfactual cuts at the handover frame, not additional physical trials."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v15_10.evaluate import ROOT,OUT,Continuity,Adaptive,inputs,records,filter_depth,store,cv,np
from copy import deepcopy
from v15_10.events import preflight


def sample(s):
    sel,ts,im,d,rr=records.old.load(s)
    with np.load(ROOT/s['path']/'selection.npz') as a:sel=(int(a['ts_ns']),*sel[1:])
    return sel,ts,im,d

def main():
    cv.setNumThreads(1);s=inputs();sel,ts,im,d=sample(s[-4]);idx=322
    baseline=Adaptive('V15.9');model=Continuity()
    for tr in (baseline,model):
        tr.select(*sel)
        for j in range(idx):
            e=tr.update(int(ts[j]),cv.cvtColor(im[j],cv.COLOR_BGR2GRAY),filter_depth(d[j]))
        assert e.state=='LOCK'
    assert len(model.support)==3
    frame=cv.cvtColor(im[idx],cv.COLOR_BGR2GRAY);depth=filter_depth(d[idx]);blank=np.zeros_like(depth)
    c,why=model._local_candidate(frame,depth,0);assert c
    _,x,y,_,_,m,f=c;u,v,patch=model.inner_bank[f];u+=x;v+=y;sl=np.s_[v:v+len(patch),u:u+len(patch)]
    same_core=np.full_like(frame,100);same_core[sl]=frame[sl]
    random_core=np.random.default_rng(159).integers(40,200,frame.shape,dtype=np.uint8);random_core[sl]=frame[sl]
    unguarded=deepcopy(model);unguarded.context=False
    cases={'changed_surround':(random_core,depth),'unchanged':(frame,depth),'empty':(np.full_like(frame,100),blank),
           'no_depth':(frame,blank),'conflicting_depth':(frame,np.full_like(depth,.65)),
           'only_copied_core':(same_core,depth),'exact_clone':(frame,depth)}
    for spec in s[-2:]:
        _,_,imgs,z=sample(spec);cases['cut_'+spec['key']]=(cv.cvtColor(imgs[-1],cv.COLOR_BGR2GRAY),filter_depth(z[-1]))
    results=[]
    for name,(g,z) in cases.items():
        for method,source in [('V15.9',baseline),('no_context',unguarded),('V15.10',model)]:
            obj=deepcopy(source);n=active=0;first=None
            for i in range(idx,idx+14):
                e=obj.update(int(ts[i]),g,z);n+=int(e.state=='LOCK');active+=int(e.depth_m is not None)
                if i==idx:first=e.state
                if e.state!='LOCK':assert e.depth_m is None and e.box is None
            results.append(dict(test=name,method=method,first=first,lock=n,measured=active))
    for delay in (300_000_000,900_000_000):
        obj=deepcopy(model);e=obj.update(obj.ts+delay,frame,depth);assert e.state!='LOCK' and e.depth_m is None
    assert preflight(depth,[blank]*10,sel[-1])[0]=='INSUFFICIENT'
    store('challenge.csv',results)
    for r in results:print(r)
    # A duplicate at exactly the same pose is an observational limit, not a pass.
    for r in results:
        if r['method']=='V15.10' and r['test'] not in ('exact_clone','unchanged'):
            assert r['lock']==r['measured']==0,r
        if r['method']=='V15.10' and r['test']=='unchanged':assert r['lock']==14,r
    return results
if __name__=='__main__':main()
