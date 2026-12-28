"""Feed archived E pairs into the new workbench, never into a live session."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys, csv, ast, hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,cv2 as cv
from v15_15.bench import Pair,filter_depth,device
from v15_15.protocol import ROOT,NEW,TAGS,versions,check_models,save
from v15_15.videos import read
from v15_12.protocol import verify_archive
OUT=ROOT/'results/v15_15';BASE=ROOT/'results/v15_14'

def rows(file):
    with file.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def main():
    cv.setNumThreads(1);v=versions();data=rows(BASE/'frames.csv');stats=[]
    for s in rows(BASE/'sources.csv'):
        if s['batch']!='E':continue
        path=ROOT/s['path'];meta=read(path/'trial.json');n=int(s['n'])
        assert not meta['simulated'] and meta['state']=='COMPLETE' and len(verify_archive(path,meta))==n
        ref={k:[q for q in data if q['trial']==s['trial'] and q['method']==k] for k in TAGS}
        assert all(len(r)==n for r in ref.values())
        ts=np.fromfile(path/'ts.i64','<i8');raw=np.memmap(path/'frames.bgr',mode='r',dtype='u1',shape=(n,224,416,3))
        z=np.memmap(path/'depth.f32',mode='r',dtype='<f4',shape=(n,224,416))
        with np.load(path/'selection.npz') as a:seed=dict(a)
        t0=int(seed['ts_ns']);seed['ts_ns']=int(seed['selected_ts_ns'])
        obj=Pair(seed,meta['roi'],meta['selection'],meta['calibration'],meta['extended']).armed_copy(t0)
        check_models(obj.models,meta['extended']);count=0;longest=0
        for i,stamp in enumerate(ts):
            a=SimpleNamespace(ts=int(stamp),raw=raw[i],preview_depth=filter_depth(z[i]),cal=meta['calibration'],outcomes={})
            obj.process(a,0);d=a.dual
            for k in TAGS:
                q=ref[k][i];assert int(q['ts_ns'])==stamp and int(q['frame'])==i+1
                for field,col in [('state','state'),('reason','reason'),('box','box'),('z_m','depth'),('candidate_mm','candidate'),('zone','zone'),('votes','ap'),('depth_votes','dv'),('hits','hits')]:
                    value=d[k+'_'+field];assert ('' if value is None else str(value))==q[col],(path.name,i+1,k,field,value,q[col])
            assert bool(d[NEW+'_witness'])==(ref[NEW][i]['witness']=='assist')
            count+=d[NEW+'_witness'];longest=max(longest,d[NEW+'_assist_ms'])
        stats.append(dict(trial=path.name,n=n,assist=count,max_ms=longest));print(stats[-1],flush=True)
    assert len(stats)==10 and sum(q['n'] for q in stats)==3237 and sum(q['assist'] for q in stats)==34 and v==versions()
    OUT.mkdir(parents=True,exist_ok=True);save(OUT/'history.json',dict(hashes=v,data=stats));print('HISTORY PASS')

if __name__=='__main__':
    with patch.object(device,'capture',side_effect=AssertionError('no capture')),patch.object(device,'bind',side_effect=AssertionError('no SDK')):main()
