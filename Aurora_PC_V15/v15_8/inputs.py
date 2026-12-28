"""Immutable paired inputs. No device source is opened."""
import csv,json,sys
from pathlib import Path
import numpy as np, cv2 as cv
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
OUT=ROOT/'results/v15_8';OUT.mkdir(exist_ok=True)
from v15_5_console import filter_depth
from v15_7.recovery import tracker as legacy
from v15_5d.stabilizer import Stabilizer

def read(p): return json.loads(p.read_text('utf-8-sig'))
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,records):
    with (OUT/p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
def sources():
    aa=rows(ROOT/'results/v15_6c/audit_20261224_1422/summary.csv');bb=ROOT/'results/v15_7/audit_20261224_153455'
    b={x['key']:x for x in rows(bb/'proxies.csv')};res=[]
    for batch,items in [('A',aa),('B',rows(bb/'checks.csv'))]:
        for a in items:
            p=ROOT/'runs'/a.get('session','20261224_153455_441065_V156C_LIVE')/a['trial'];m=read(p/'trial.json');key=a['key']
            proxy=int(a['scene_proxy_frame'] if batch=='A' else b[key]['proxy_frame'])
            assert m['state']=='COMPLETE' and not m['simulated'] and m['planned_s']==3 and m['case']==key[2:]
            res.append(dict(key=batch+key,trial=a['trial'],path=str(p.relative_to(ROOT)),n=m['frames'],proxy=proxy,confirmed=m['confirmation_frame'],case=m['case']))
        assert [x['case'] for x in res[-8:]]==['C01','C02','C04','C05']*2
    assert len(set(x['trial'] for x in res))==16 and [sum(x['n'] for x in res if x['key'][0]==k) for k in 'AB']==[2425,2435]
    return res

def load(s):
    p=ROOT/s['path'];m=read(p/'trial.json');n=s['n'];r=rows(p/'frames.csv');ts=np.fromfile(p/'ts.i64','<i8');im=np.memmap(p/'frames.bgr',mode='r',dtype='u1').reshape(n,224,416,3);d=np.memmap(p/'depth.f32',mode='r',dtype='<f4').reshape(n,224,416)
    assert len(r)==len(ts)==n==m['persisted'] and np.all(np.diff(ts)>0)
    assert all(int(a['ts_ns'])==int(t) and a['trial_id']==p.name and int(a['frame'])==i and int(a['selection'])==m['selection'] for i,(a,t) in enumerate(zip(r,ts),1))
    marks=[json.loads(x) for x in (p/'events.jsonl').read_text('utf-8-sig').splitlines()];assert marks==m['events'] and all(e['ts_ns']==ts[e['frame']-1] for e in marks)
    assert ts[-1]-ts[s['confirmed']-1]>=6e9
    with np.load(p/'selection.npz') as a:sel=(int(ts[0])-66666667,cv.cvtColor(a['bgr'],cv.COLOR_BGR2GRAY),a['z_m'],m['roi'])
    return sel,ts,im,d,r

def inspect():
    items=sources();write('sources.csv',items);diag=[]
    for s in items:
        sel,ts,im,d,r=load(s);x,y,b,h=sel[-1];template=sel[1][y:h,x:b];f=legacy('C');f.select(*sel);i=s['proxy']-1
        print(s['key'],s['n'],i+1,round(f.anchor,3),end=' ')
        for j in [i,i+5,i+10,i+20,i+40,i+60,len(ts)-1]:
            g=cv.cvtColor(im[j],cv.COLOR_BGR2GRAY);obs=[]
            for k,(w,hh,_) in f.bank.items():
                t=cv.resize(template,(w,hh),interpolation=cv.INTER_LINEAR if k>=1 else cv.INTER_AREA);_,peak,_,(u,v)=cv.minMaxLoc(cv.matchTemplate(g[y-35:h+35,x-64:b+64],t,cv.TM_CCOEFF_NORMED));u+=x-64;v+=y-35;zz=d[j,v:v+hh,u:u+w];zz=zz[(zz>=.25)&(zz<=3)]
                obs.append((round(peak,3),round(k,2),round(float(np.median(zz)),3) if len(zz) else 0,u,v))
            a=max(obs);print(a[:3],end=' ');diag.append(dict(key=s['key'],frame=j+1,anchor=f.anchor,best=a,all_scales=obs))
        print()
    write('scale_probe.csv',diag)
if __name__=='__main__':inspect()
