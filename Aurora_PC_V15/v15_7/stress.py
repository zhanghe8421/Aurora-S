"""Small adversarial fixtures for V15.7; not camera evidence."""
from pathlib import Path
import sys
import numpy as np
import cv2 as cv

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from v15_7.recovery import tracker

F06=ROOT/'runs/20261223_164838_188404_F06_LIVE'

def iou(a,b):
    if a is None or b is None:return 0.
    x,y,r,d=a;u,v,j,k=b; inter=max(0,min(r,j)-max(x,u))*max(0,min(d,k)-max(y,v)); union=(r-x)*(d-y)+(j-u)*(k-v)-inter
    return inter/union if union else 0.

def cases():
    clip=sorted(F06.glob('occlusion_*/raw.npz'))[1]
    a=np.load(clip); patch=cv.cvtColor(a['rgb'][0],cv.COLOR_RGB2GRAY)[54:76,210:234]; zpatch=a['z_m'][0,54:76,210:234]
    x,y=58,36; box=(x,y,x+24,y+22); bg=np.full((94,148),90,np.uint8); zd=np.zeros(bg.shape,np.float32)
    def scene(dx=0,mode='real'):
        im=bg.copy(); d=zd.copy(); reg=np.s_[y:y+22,x+dx:x+dx+24]; im[reg]=patch
        if mode=='real': d[reg]=zpatch
        elif mode=='diff': d[reg]=zpatch+.17
        elif mode=='missing': d[reg]=0
        return im,d
    for name,hide,mode in [('return3',42,'return'),('return7',98,'return'),('absent',98,'absent'),('clone_far',42,'clone_far'),('clone_same',42,'clone_same')]:
        ims=[]; zs=[]; gt=[]
        for i in range(155):
            if i<18:
                im,d=scene(0,'real'); expected=0
            elif i<18+hide:
                im,d=bg.copy(),zd.copy(); expected=None
            elif mode=='return':
                im,d=scene(12,'real'); expected=12
            elif mode=='absent':
                im,d=bg.copy(),zd.copy(); expected=None
            elif mode=='clone_far':
                im,d=scene(0,'diff'); expected=None
            else:
                im,d=scene(0,'real'); expected=None
            ims.append(im); zs.append(d); gt.append(None if expected is None else (x+expected,y,x+expected+24,y+22))
        yield name,np.arange(155,dtype='int64')*71_428_571,ims,zs,box,gt

def run(method,ts,ims,zs,box):
    f=tracker(method); f.select(int(ts[0]),ims[0],zs[0],box); out=[]
    for t,im,z in zip(ts[1:],ims[1:],zs[1:]):out.append(f.update(int(t),im,z))
    return out

def main():
    rows=[]
    for name,ts,ims,zs,box,gt in cases():
        for method in ('C','V15.7-M','V15.7-D','V15.7'):
            out=run(method,ts,ims,zs,box); false=correct=0
            for i,e in enumerate(out,1):
                target=gt[i]
                if e.box is None:continue
                if target is not None and iou(e.box,target)>=.6:correct+=1
                else:false+=1
            rows.append(dict(case=name,method=method,frames=len(out),correct=correct,false_lock=false,restore_events=sum(e.reason.startswith('restored') for e in out),final_state=out[-1].state,final_reason=out[-1].reason))
    import csv
    p=ROOT/'results/v15_7/synthetic.csv';p.parent.mkdir(exist_ok=True)
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for r in rows:print(r)
    # Explicit known-boundary checks, not acceptance claims.
    for method in ('V15.7-M','V15.7-D','V15.7'):
        assert next(r for r in rows if r['case']=='return3' and r['method']==method)['final_state']=='LOCK'
        assert next(r for r in rows if r['case']=='return7' and r['method']==method)['final_state']=='RESELECT'
        assert next(r for r in rows if r['case']=='clone_far' and r['method']==method)['false_lock']==0
    print('PASS synthetic safety checks; clone_same remains an intentional indistinguishability boundary')
if __name__=='__main__':main()
