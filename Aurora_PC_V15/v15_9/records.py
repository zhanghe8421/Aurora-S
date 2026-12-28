from pathlib import Path
import sys,csv,json,hashlib
import numpy as np,cv2 as cv
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from v15_8 import inputs as old
from v15_8.protocol import verify_archive,versions
from v15_5_console import filter_depth
from v15_5d.stabilizer import Stabilizer
OUT=ROOT/'results/v15_9';OUT.mkdir(exist_ok=True,parents=True)
D=ROOT/'results/v15_8/D_round1_164326'
SESSION=ROOT/'runs/20261224_164326_103694_9079380a32_V158_LIVE'
read=old.read;rows=old.rows

def write(name,items):
    with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)

def sources():
    ss=old.sources();scenes={x['case']:x for x in rows(D/'scenes.csv')}
    for x in rows(D/'inventory.csv'):
        if x['group']=='review':continue
        p=SESSION/x['trial'];m=read(p/'trial.json');case=x['case'];extra=x['group']=='extra'
        proxy=99 if extra else int(scenes[case]['back'] or (int(scenes[case]['cue'])+1))
        ss.append(dict(key='D01-early' if extra else case,trial=p.name,path=str(p.relative_to(ROOT)),n=m['frames'],proxy=proxy,confirmed=m['confirmation_frame'],case=case))
    assert len(ss)==len(set(x['trial'] for x in ss))==27 and sum(x['n'] for x in ss)==8699
    for s in ss:
        s['group']='negative' if s['case'] in ('C04','C05','D07','D08','D09') else 'motion' if s['case']=='D10' else 'return'
    return ss

def load(s):
    sel,ts,im,d,rr=old.load(s);p=ROOT/s['path'];m=read(p/'trial.json');assert not m['simulated'] and m['state']=='COMPLETE'
    if s['case'].startswith('D'):
        verify_archive(p,m)
        with np.load(p/'selection.npz') as a:sel=(int(a['ts_ns']),*sel[1:])
    return sel,ts,im,d,rr

def inspect():
    print('frozen',versions()['v15_8/spatial.py']);ss=sources();write('sources.csv',ss)
    for s in ss:
        sel,ts,im,d,rr=load(s);_,g,z,(x,y,r,b)=sel;region=z[y:b,x:r];plane=np.median(region[region>0]);mask=np.abs(region-plane)<=max(.035,.1*plane)
        print(s['key'],len(ts),r-x,b-y,round(float(plane),3),round(mask.mean(),2))
        if s['key'] not in ('D04','D01-early'):continue
        for a in range(0,b-y,2):print(''.join(' ' if not ok else ' .:;!%$#@'[min(8,int(v)//28)] for v,ok in zip(g[y+a,x:r],mask[a])))
        if s['key']=='D04':
            for i in [115,160,210,315]:
                other=cv.cvtColor(im[i],cv.COLOR_BGR2GRAY);out=[]
                for size in [18,20,22,24,26,28,30,32,34,36,38,40]:
                    u=(r+x-size)//2;v=(b+y-size)//2;ref=g[v:v+size,u:u+size];best=(-1,)
                    for scale in np.arange(.65,1.001,.025):
                        t=cv.resize(ref,(round(scale*size),)*2,interpolation=cv.INTER_AREA);_,score,_,(xx,yy)=cv.minMaxLoc(cv.matchTemplate(other[20:102,175:280],t,cv.TM_CCOEFF_NORMED));best=max(best,(round(score,3),len(t),xx+175,yy+20))
                    out.append((size,*best))
                print(i+1,out)
if __name__=='__main__':inspect()
