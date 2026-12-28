"""Fixed V15.6-C live data audit. Input files read only. Counterfactual changes in RAM only."""
from pathlib import Path
import json,csv,ast,collections,math
import cv2 as cv,numpy as np
from v15_6c.recovery import tracker
from v15_5_console import filter_depth
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/v15_6c/audit_20261224_1422';OUT.mkdir(exist_ok=True)
SESS=['20261224_141452_030293_V156C_LIVE','20261224_142456_490756_V156C_LIVE']
def read(p):return json.loads(p.read_text('utf-8-sig'))
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(fn,items):
    with (OUT/fn).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
paths=sorted((p for s in SESS for p in (ROOT/'runs'/s).glob('C*/trial.json')),key=lambda p:read(p)['created']);assert len(paths)==8
def get(f):
    p=f.parent;meta=read(f);r=rows(p/'frames.csv');lay=read(p/'layout.json');ts=np.fromfile(p/'ts.i64',dtype='<i8');n=len(ts)
    g=np.memmap(p/'frames.bgr',mode='r',dtype='uint8').reshape((n,*lay['bgr_shape']));d=np.memmap(p/'depth.f32',mode='r',dtype='<f4').reshape((n,*lay['depth_shape']));return meta,r,ts,g,d

def diagnostic():
    out=[];trace=[]
    for ix in [1,5]:
        path=paths[ix];p=path.parent;meta,r,ts,im,d=get(path);gray=[cv.cvtColor(a,cv.COLOR_BGR2GRAY) for a in im];z=[filter_depth(a) for a in d];ref=np.load(p/'selection.npz');g=cv.cvtColor(ref['bgr'],cv.COLOR_BGR2GRAY)
        for k in 'BC':
            for dur in (None,6):
                model=tracker(k);model.select(int(ts[0])-66666667,g,ref['z_m'],meta['roi']);res=[];changed=False
                for j,t in enumerate(ts):
                    e=model.update(int(t),gray[j],z[j]);res.append(e)
                    if dur and not changed and model.lost is not None:
                        model.budget=float(dur);changed=True
                    trace.append(dict(round=ix//4+1,method=k,variant='set6' if dur else 'default',frame=j+1,time=r[j]['arrival_s'],state=e.state,reason=e.reason,box=e.box,votes=e.votes,depth=e.depth_votes,confirmation=e.confirmations,budget_s=e.budget_s))
                diff=[j+1 for j,e in enumerate(res) if e.state!=r[j][k+'_state']];firstlost=next(j for j,e in enumerate(res) if e.state!='LOCK');rec=[j for j,e in enumerate(res) if e.reason=='restored'];m=dict(round=ix//4+1,method=k,variant='set6' if dur else 'default',n=len(ts),live_state_differences=len(diff),first_search_frame=firstlost+1,first_budget=res[firstlost].budget_s,restored_frames=';'.join(str(j+1) for j in rec),final_state=res[-1].state,post_loss_locks=sum(e.state=='LOCK' for e in res[firstlost:]),final_box=res[-1].box);out.append(m);print(m,flush=True)
    write('diagnostic.csv',out);write('diagnostic_timeline.csv',trace)
if __name__=='__main__':diagnostic()
