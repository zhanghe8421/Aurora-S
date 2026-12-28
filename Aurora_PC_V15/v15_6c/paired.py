"""Replay the exact same initial frame and operator box in B/C. No SDK session."""
from pathlib import Path
import sys,csv,json,statistics as st,time
import numpy as np,cv2 as cv
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from v15_6c.recovery import tracker
from v15_5d.stabilizer import Stabilizer
OUT=ROOT/'results/v15_6c';OUT.mkdir(parents=True,exist_ok=True)

def read(p):return json.loads(p.read_text('utf-8-sig'))
def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(file,records):
    with (OUT/file).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
def first(a,n=3):return next((i for i in range(len(a)-n+1) if all(a[i:i+n])),None)
def overlap(a,b):
    if not a:return 0.
    x,y,r,s=a;u,v,j,k=b;i=max(0,min(r,j)-max(x,u))*max(0,min(s,k)-max(y,v));return i/((r-x)*(s-y)+(j-u)*(k-v)-i)
def run(method,ts,gray,dep,box):
    f=tracker(method);f.select(int(ts[0]),gray[0],dep[0],box);zfilter=Stabilizer('D7');res=[]
    for i in range(1,len(ts)):
        tick=time.perf_counter_ns();e=f.update(int(ts[i]),gray[i],dep[i]);ms=(time.perf_counter_ns()-tick)/1e6
        z=zfilter.update(int(ts[i])/1e9,1000*e.depth_m if e.depth_m is not None else None,e.box,e.state=='LOCK',9,1)
        if e.reason=='restored':
            assert e.votes>=3 and e.depth_votes>=3 and e.confirmations>=4 and int(ts[i])>=f.cooldown_until
        if e.state!='LOCK':assert e.box is None and z.mm is None
        res.append(dict(method=method,frame=i+1,ts_ns=ts[i],state=e.state,reason=e.reason,box=e.box,iou=overlap(e.box,box),votes=e.votes,depth_votes=e.depth_votes,confirm=e.confirmations,budget=e.budget_s,candidate=z.state=='OUTPUT',ms=ms))
    return res

def main():
    source=[('return_proxy','20261224_085012_352338_F06_LIVE'),('absent','20261224_132517_442179_F06_LIVE'),('replacement','20261224_133529_074372_F06_LIVE')]
    events=rows(ROOT/'results/v15_6/A03_20261224_085012/episodes.csv');a04=rows(ROOT/'results/v15_6b/A04_20261224_1334/trials.csv');summ=[];details=[]
    for group,session in source:
        for j,path in enumerate(sorted((ROOT/'runs'/session).glob('occlusion_*/raw.npz')),1):
            p=path.parent;plan=read(p/'plan.json'); assert not plan['simulated']
            with np.load(path) as a:ts=a['ts_ns'];g=[cv.cvtColor(im,cv.COLOR_RGB2GRAY) if im.ndim==3 else im for im in a['rgb']];d=a['z_m'];t=a['arrival_s']
            assert all(np.diff(ts)>0);ev=rows(p/'events.csv');assert len(ev)==len(ts) and all(int(r['ts_ns'])==v for r,v in zip(ev,ts));tex=np.array([float(r['texture']) for r in ev])[1:];t=t[1:]
            if group=='return_proxy':
                e=next((r for r in events if int(r['trial'])==j and r['main']=='True'),None);on=float(e['start_s']) if e else None;back=float(e['back_s']) if e else None
            else:
                r=next(r for r in a04 if r['source']==p.name);on=float(r['loss_s']);back=None
            for method in ('B','C'):
                rr=run(method,ts,g,d,plan['roi']);details.extend([dict(group=group,trial=j,t=ti,**v) for v,ti in zip(rr,t)])
                lock=np.array([v['state']=='LOCK' for v in rr]);aligned=np.array([v['iou']>=.6 for v in rr]);candidate=np.array([v['candidate'] for v in rr]);mask=t>=on-.00051 if on else np.zeros(len(t),bool);score='excluded';lag=dep=None;duration=None;post=postok=None
                if back is not None:
                    aft=t>=back-.00051;mask=mask&~aft;duration=round(back-on,3);good=aft&aligned&lock&(tex>=.90);i=first(good);k=first(good&candidate);post=int(aft.sum());postok=int(good.sum());lost=bool(np.any(mask&~lock))
                    if i is not None:lag=round((t[i+2]-back)*1000)
                    if k is not None:dep=round((t[k+2]-back)*1000)
                    score='recovered' if lag is not None and lost else 'kept' if lag is not None else 'missed'
                elif on is not None:score='negative_window'
                r=dict(group=group,trial=j,method=method,seconds=plan['seconds'],frames=len(t),result=score,proxy_s=duration,confirm_ms=lag,depth_ms=dep,post=post,aligned=postok,window=int(mask.sum()),window_locks=int((mask&lock).sum()),window_candidates=int((mask&candidate).sum()),restored=sum(v['reason']=='restored' for v in rr),source=p.name)
                summ.append(r);print(group,j,method,score,lag,dep,postok,post,r['window_locks'],r['window_candidates'],r['restored'])
    write('paired.csv',summ);write('timeline.csv',details)
    assert len(summ)==20 and len(details)==2*(942+649-10)
    for m in ('B','C'):
        v=[r for r in summ if r['method']==m and r['result']=='recovered'];print(m,len(v),st.mean(r['confirm_ms'] for r in v),st.mean(r['depth_ms'] for r in v if r['depth_ms'] is not None))
if __name__=='__main__':main()
