"""Read-only PC replay. Keep old protocols intact; optional E01/E08 are included when complete."""
import sys,csv,time,hashlib,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import cv2 as cv,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from v15_11.evaluate import inputs,observe,read,records,sample,verify_archive,filter_depth,Foreground
from v15_12.protocol import verify_archive as verify_e,versions
from v15_12.audit_round1 import IDS,SESSION
from v15_13.texture import Texture
OUT=ROOT/'results/v15_13';OLD='V15.11';NEW='V15.13'

def write(name,rr):
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for a in rr for k in a)));w.writeheader();w.writerows(rr)

def sources():
    all_s=inputs();pending=[]
    paths=[SESSION/i for i in IDS]
    paths.extend(p.parent for p in sorted(ROOT.glob('runs/*_V1512_LIVE/E0[18]_*/trial.json')))
    for p in paths:
        m=read(p/'trial.json');assert not m['simulated'] and not m['control']
        if m['state']!='COMPLETE':pending.append(dict(trial=p.name,reason=m.get('reason',m['state']),n=m.get('frames',0)));continue
        c=m['case'];group='negative' if c=='E07' else 'motion' if c in ('E01','E08') else 'return'
        all_s.append(dict(key=c,case=c,group=group,batch='E',n=m['frames'],trial=p.name,path=str(p.relative_to(ROOT)),confirmed=m['confirmation_frame'],proxy=m['automatic_hints']['auto_visible'] or m['events'][1]['frame']+1))
    assert len({s['trial'] for s in all_s})==len(all_s)
    return all_s,pending

def load(s):
    p=ROOT/s['path'];m=read(p/'trial.json')
    if s['batch']=='E':
        rr=verify_e(p,m);sel,ts,im,d=sample(s)
    elif s['batch']=='recent':
        rr=verify_archive(p,m);sel,ts,im,d=sample(s)
    else:sel,ts,im,d,rr=records.load(s)
    return m,sel,ts,[(cv.cvtColor(a,cv.COLOR_BGR2GRAY),filter_depth(b)) for a,b in zip(im,d)],rr

def job(s):
    cv.setNumThreads(1);m,sel,ts,frames,live=load(s);negative=s['group']=='negative'
    data=[];detail=[];baseline=None
    for label,model in [(OLD,Foreground(extended=negative)),(NEW,Texture(extended=negative))]:
        start=time.perf_counter();model.select(*sel);ms=(time.perf_counter()-start)*1e3
        stats,obs=observe(model,frames,ts,m['selection'],m['events'][1]['frame'],s['proxy']-1,s['confirmed'],negative)
        if label==OLD:
            baseline=obs
            if s['batch']=='E':
                for q,r in zip(obs,live):
                    for col,field in [('state','state'),('reason','reason'),('box','box'),('z_m','depth'),('candidate_mm','candidate'),('hits','hits')]:
                        val=q[field];assert ('' if val is None else str(val))==r[OLD+'_'+col],(s['key'],q['frame'],col,val,r[OLD+'_'+col])
        changes=sum(any(q[c]!=r[c] for c in ('state','reason','box','depth','candidate')) for q,r in zip(obs,baseline))
        data.append(dict(**s,method=label,selection_ms=round(ms,3),changed=changes,**model.selection,**stats))
        if s['batch']=='E' or changes:
            detail.extend(dict(trial=s['trial'],case=s['key'],method=label,ts_ns=int(t),**r) for t,r in zip(ts,obs))
    return data,detail

def main():
    s,pending=sources();v=versions();summ=[];details=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for lines,obs in pool.map(job,s):summ.extend(lines);details.extend(obs)
    assert versions()==v
    for name in ('texture.py','evaluate.py'):
        path='v15_13/'+name;v[path]=hashlib.sha256((ROOT/path).read_bytes()).hexdigest()
    write('versions',[dict(file=k,sha256=value) for k,value in v.items()]);write('sources',s);write('excluded',pending);write('trials',summ);write('frames',details)
    for r in summ:
        if r['batch']=='E' or r['changed']:print(r['key'],r['method'],r['status'],r['first'],r['after_lock'],r['after_n'],r['post_can'],r['changed'])
    print('PASS',len(s),sum(r['n'] for r in s),pending)
if __name__=='__main__':main()
