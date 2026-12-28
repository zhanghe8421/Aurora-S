"""E06 scale sweep on synthetic pairs, using fixed 14 Hz sensor timestamps."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v15_12.bench import Trio,Demo,device,np,cv
from v15_12.protocol import ROOT,TAGS,NEW,BUILD,versions,save

def main():
    cv.setNumThreads(1);src=Demo();src.prepare('E06');g0,d0=src.pair();roi=src.roi('E06');seed=dict(ts_ns=0,bgr=cv.cvtColor(g0,cv.COLOR_GRAY2BGR),z_m=d0);out=[]
    for ratio in [1.20,1.25,1.30,4/3]:
        size=round(38*ratio);x=208-size//2;y=112-size//2;g1=np.full_like(g0,60);z1=np.zeros_like(d0)
        g1[y:y+size,x:x+size]=cv.resize(src.texture,(size,size),interpolation=cv.INTER_LINEAR);z1[y:y+size,x:x+size]=.4/ratio
        trio=Trio(seed,roi,1,src.cal);counts={k:0 for k in TAGS};rest={k:[] for k in TAGS}
        for j in range(1,147):
            if j<=20:g,z=g0,d0
            elif j<=62:g,z=np.full_like(g0,60),np.zeros_like(d0)
            else:g,z=g1,z1
            a=SimpleNamespace(ts=j*71428571,raw=cv.cvtColor(g,cv.COLOR_GRAY2BGR),preview_depth=z,cal=src.cal,outcomes={});trio.process(a,0)
            if j>62:
                for k,e in a.outcomes.items():
                    counts[k]+=int(e.state=='LOCK')
                    if e.reason.startswith('restored'):rest[k].append(j)
        q=dict(size=size,scale=ratio,z_cm=40/ratio,frames=84,counts=counts,restores=rest,upper_scale=max(trio.models[NEW].bank));print(q,flush=True);out.append(q)
    save(ROOT/'results/v15_12/scales.json',dict(build=BUILD,versions=versions(),probes=out))
if __name__=='__main__':
    with patch.object(device,'capture',side_effect=AssertionError('no capture')),patch.object(device,'bind',side_effect=AssertionError('no SDK')):main()
