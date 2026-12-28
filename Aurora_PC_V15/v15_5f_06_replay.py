"""Post-hoc sensitivity analysis only. No change to received live events."""
from v15_5f_06 import locate,reference,evaluate,OUT,ROOT
from v15_5_console import filter_depth
from v15_5e_monitor import Monitor
from v15_4_tank import TankFusion
from fusion import Config
import json,csv,numpy as np,cv2 as cv
P=ROOT/'runs/20261223_164838_188404_F06_LIVE';D=OUT/P.name/'replay';D.mkdir(exist_ok=True);ref=reference();cal=json.loads((P/'session.json').read_text('utf8'))['calibration'];summary=[]
for f in sorted(P.glob('occlusion_*/raw.npz')):
    dest=D/f.parent.name;dest.mkdir(exist_ok=True);plan=json.loads((f.parent/'plan.json').read_text('utf8'));plan['offline']=True
    with np.load(f) as a:ts,ims,z,t=a['ts_ns'],a['rgb'],a['z_m'],a['arrival_s']
    tmp=[cv.cvtColor(x,cv.COLOR_RGB2GRAY) if x.ndim==3 else x for x in ims]
    locs=[locate(g,d,ref) for g,d in zip(tmp[:6],z[:6])];print(locs)
    if not locs[0] or len(set(locs))!=1:continue
    box=locs[0];x,y,r,b=box;plan['roi']=box;tr=TankFusion();cfg=Config();obs=Monitor();ref0=np.median([g[y:b,x:r] for g in tmp[:12]],axis=0).astype('uint8');rows=[]
    try:
        for i,(stamp,rgb,dep,gray) in enumerate(zip(ts,ims,z,tmp)):
            a=tr.step((int(stamp),rgb,filter_depth(dep),cal),cfg)
            if not i:tr.select(a,box);continue
            obs.accept(a,0,0);pt=a.comparison[-1];iou=0.
            if a.box:
                u,v,j,k=a.box;inter=max(0,min(j,r)-max(x,u))*max(0,min(k,b)-max(y,v));iou=inter/((r-x)*(b-y)+(j-u)*(k-v)-inter)
            rows.append(dict(frame=i+1,ts_ns=int(stamp),t=float(t[i]),texture=float(cv.matchTemplate(gray[y:b,x:r],ref0,cv.TM_CCOEFF_NORMED)[0,0]),lock=a.state=='LOCK',state=a.state,zone=a.zone,box=json.dumps(a.box),iou=iou,D0_mm=pt.values[0],D7_mm=pt.values[2],candidate_mm=pt.values[2] if pt.state=='OUTPUT' else None))
    finally:tr.close()
    res=evaluate(rows,plan,dest);summary.append(dict(attempt=f.parent.name,roi=str(box),result=res['result'],duration=res.get('observed_low_to_return_s'),lock_confirmation=res.get('lock_confirmation_s'),depth_confirmation=res.get('depth_confirmation_s'),low_candidates=res.get('candidates_during_low_texture'),depth_valid=len(rows)-res['no_output_frames'],n=len(rows)));print(summary[-1])
if summary:
    with (D/'sensitivity.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
