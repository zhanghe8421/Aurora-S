"""Frozen F-series cohort and earlier regression set; read-only input."""
from pathlib import Path
import sys,csv,os,hashlib,json
import numpy as np,cv2 as cv
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from v15_14 import evaluate as old
from v15_15.protocol import verify_archive,versions,CASES
from v15_15.videos import read
from v15_5_console import filter_depth
SESSION=ROOT/'runs/20261226_154823_436048_2ec01eecb1_V1515_LIVE'
OUT=ROOT/'results/v15_16'

def cohort():
    studies=[]
    for file in sorted(SESSION.glob('F*/trial.json')):
        m=read(file)
        if m['state']!='COMPLETE':continue
        k=m['case']; assert not m['simulated'] and not m['control'] and m['trial_id']==file.parent.name
        studies.append(dict(key=k,group={'F08':'return','F09':'negative'}.get(k,'motion'),batch='F',trial=file.parent.name,n=m['frames'],path=str(file.parent.relative_to(ROOT)),confirmed=m['confirmation_frame'],proxy=m['automatic_hints']['auto_visible'] or m['events'][1]['frame']+1))
    assert len(studies)==12 and {s['key'] for s in studies}==set(CASES) and sum(s['n'] for s in studies)==4739
    return studies

def load(s):
    if s['batch']!='F':return old.v.load(s)
    p=ROOT/s['path'];m=read(p/'trial.json');rows=verify_archive(p,m);n=len(rows)
    with np.load(p/'selection.npz') as a:seed=(int(a['ts_ns']),cv.cvtColor(a['bgr'],cv.COLOR_BGR2GRAY),a['z_m'],m['roi'])
    ts=np.fromfile(p/'ts.i64','<i8');rgb=np.memmap(p/'frames.bgr',mode='r',dtype='u1',shape=(n,224,416,3));z=np.memmap(p/'depth.f32',mode='r',dtype='<f4',shape=(n,224,416))
    return m,seed,ts,[(cv.cvtColor(a,cv.COLOR_BGR2GRAY),filter_depth(b)) for a,b in zip(rgb,z)],rows

def write(name,rr):
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rr for k in r)));w.writeheader();w.writerows(rr)
