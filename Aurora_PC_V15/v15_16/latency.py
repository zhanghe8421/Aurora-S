"""Single process, alternating order. Timings cover tracker.update only."""
from data import *
from v15_16.bridge import Bridge
from v15_14.ensemble import Ensemble
import time

if __name__=='__main__':
    cv.setNumThreads(1);data=list(old.v.records.rows(OUT/'frames.csv'));rows=[]
    for s in cohort():
        meta,sel,ts,frames,live=load(s)
        alg=[('V15.14',Ensemble),('V15.16',Bridge)]
        for rep in range(2):
            for label,cls in (alg if rep==0 else alg[::-1]):
                ref=[q for q in data if q['method']==label and q['trial']==s['trial']];assert len(ref)==len(frames)
                model=cls(extended=meta['extended']);model.select(*sel)
                for i,(g,z) in enumerate(frames):
                    start=time.perf_counter_ns();e=model.update(int(ts[i]),g,z);duration=(time.perf_counter_ns()-start)/1e6
                    assert (e.state,e.reason,str(e.box or ''))==(ref[i]['state'],ref[i]['reason'],ref[i]['box'])
                    rows.append(dict(key=s['key'],repeat=rep+1,method=label,frame=i+1,ms=round(duration,4)))
    write('latency',rows)
    for label,_ in alg:
        x=np.array([q['ms'] for q in rows if q['method']==label]);print(label,len(x),np.percentile(x,[50,95,99,100]),'over 50ms',int(sum(x>50)))
