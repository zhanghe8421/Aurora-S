"""Aurora S: bounded, read-only acquisition for PC tank tests. No firmware changes."""
from pathlib import Path
from datetime import datetime
import csv, json, sys, time, threading
from collections import Counter
import numpy as np
import cv2 as cv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'Aurora_PC_V13AB'))
import device, geometry


def save_json(path, data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False,default=lambda n:n.item()),'utf8')


def png(path, bgr):
    cv.imencode('.png',bgr)[1].tofile(str(path))


def acquire(label, n, process, duration=None):
    out=ROOT/'results'/'v15_5'/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+label)
    out.mkdir(parents=True,exist_ok=False)
    print(out,flush=True)
    stop=threading.Event(); stamps=[]; arrivals=[]; preview=[]; depths=[]
    data={'label':label,'requested_frames':n,'requested_sec':duration,'device_ip':'192.168.11.1'}
    def emit(k,v):
        if k in ('device','calibration'): data[k]=v
        if k=='status': print(v,flush=True)
        if k=='preview': preview.append(v[0])
        if k=='depth': depths.append(v)
        if k!='aligned':return
        ts,rgb,z,cal=v
        if stamps and ts<=stamps[-1]:raise ValueError('时间戳非递增')
        stamps.append(ts);arrivals.append(time.monotonic())
        process(out,len(stamps),v)
        if (duration is not None and arrivals[-1]-arrivals[0]>=duration) or (n and len(stamps)>=n):stop.set()
    timer=threading.Timer(20+(duration or n/8),stop.set);timer.daemon=True;timer.start()
    try:
        device.capture(data['device_ip'],stop,emit)
        if not stamps or (n and len(stamps)<n) or (duration and arrivals[-1]-arrivals[0]<duration):raise TimeoutError('采样未完成')
    except Exception as e:
        data['error']=str(e);raise
    finally:
        timer.cancel()
        data.update(preview_pairs=len(preview),depth_frames=len(depths),aligned=len(stamps),also_preview=len(set(stamps)&set(preview)))
        if len(stamps)>1:
            d=np.diff(stamps)/1e6; dt=arrivals[-1]-arrivals[0]
            data.update(wall_s=dt,arrival_fps=(len(stamps)-1)/dt,device_fps=1000/d.mean(),gap_ms_p50_p95_max=np.percentile(d,[50,95,100]).tolist(),gaps_over_150ms=int(sum(d>150)))
        save_json(out/'session.json',data)
        print({k:v for k,v in data.items() if k!='calibration'},flush=True)
    return out


def probe():
    rows=[]
    def sample(out,i,pair):
        ts,rgb,z,c=pair; fx,fy,cx,cy=geometry.validate(c,z.shape)
        mask=np.isfinite(z)&(z>0); axis=geometry.measure(z,c,(round(cx),round(cy)))
        rows.append([i,ts,mask.mean(),axis['valid'],axis.get('z_m'),axis['reason']])
        if i in (1,45,90):
            bgr=cv.cvtColor(rgb,cv.COLOR_GRAY2BGR if rgb.ndim==2 else cv.COLOR_RGB2BGR)
            png(out/f'frame_{i}.png',bgr)
            np.save(out/f'depth_{i}.npy',z)
            vis=cv.applyColorMap((np.clip(np.where(mask,z,0),0,3)*85).astype('uint8'),cv.COLORMAP_TURBO);vis[~mask]=0
            png(out/f'map_{i}.png',np.hstack([bgr,vis]))
    out=acquire('probe',90,sample)
    with (out/'probe.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['frame','ts_ns','positive_fraction','axis_valid','axis_z_m','reason']);w.writerows(rows)
    print('axis',Counter(r[-1] or 'ok' for r in rows),'mean positive',np.mean([r[2] for r in rows]))

if __name__=='__main__':probe()
