"""F-01: one 300 s live session. No actuator or configuration writes."""
import time,csv,json,sys,shutil
from pathlib import Path
from datetime import datetime
from collections import Counter
import numpy as np
import cv2 as cv
from fusion import Config
from v15_5e_console import CompareSession,ROOT
from v15_5_probe import save_json,png

ROI=(208,54,232,76); X,Y,R,B=ROI
PROBE='20261223_161419_220314_probe'
class Live(CompareSession):
    def __init__(self):
        self.obs=[]; self.matches=[]; self.ref=cv.imdecode(np.fromfile(ROOT/'results'/'v15_5'/PROBE/'frame_90.png',np.uint8),0)[Y:B,X:R]
        super().__init__('192.168.11.1',Config(mode='roi',udcp=False,flow=True,scale=True,predict=False,spatial=True),'V155F_F01_40cm')
    def emit(self,key,value):
        if key=='aligned':
            ts,rgb,z,cal=value
            gray=rgb if rgb.ndim==2 else cv.cvtColor(rgb,cv.COLOR_RGB2GRAY)
            score=float(cv.matchTemplate(gray[Y:B,X:R],self.ref,cv.TM_CCOEFF_NORMED)[0,0]); self.matches.append(score)
            if len(self.obs)>6000:raise ValueError('abnormal frame count')
            self.obs.append((ts,score,z[Y:B,X:R].copy(),gray[Y:B,X:R].copy()))
        super().emit(key,value)

def main():
    if shutil.disk_usage(ROOT).free<1024**3:raise OSError('disk space')
    s=Live();print(s.path,flush=True);beg=time.monotonic();info=dict(id='F-01',wall_start=s.start_time,probe=PROBE,roi=ROI,reference_z_m=None,enclosure_mm=400,seconds=300,config=vars(s.cfg),complete=False)
    def wait(test,limit):
        deadline=time.monotonic()+limit
        while time.monotonic()<deadline:
            if s.stop.is_set():raise RuntimeError(s.error or 'stopped')
            f=s.view()[0]
            if f and test(f[0]):return f
            time.sleep(.005)
        raise TimeoutError(s.error or s.message)
    try:
        f=wait(lambda a:len(s.matches)>=8 and min(s.matches[-5:])>.78,18)
        a,_,epoch=f;info.update(initial_ncc=s.matches[-1],select_ts=int(a.ts))
        s.change(s.cfg,('select',a,ROI,epoch))
        f=wait(lambda a:a.state=='LOCK' and a.m['valid'],5);a=f[0];start=time.monotonic();end=start+300
        info.update(start_ts=int(a.ts),first_z_mm=a.m['z_m']*1000,device=s.name,wall_start_eval=datetime.now().astimezone().isoformat());save_json(s.path/'F01.json',info)
        s.archive();print('START',info,flush=True);nxt=0;last=a.ts
        while True:
            elapsed=time.monotonic()-start;f=s.view()[0]
            if s.stop.is_set():raise RuntimeError(s.error or 'unexpected end')
            if f:
                a=f[0];last=a.ts
                if elapsed>=nxt:
                    point=a.comparison[-1];progress=dict(elapsed_s=round(elapsed,2),device_s=round((last-info['start_ts'])/1e9,3),state=a.state,values=point.values,counts=dict(s.observer.counts),link=dict(s.counts),match=s.matches[-1]);save_json(s.path/'progress.json',progress);print(progress,flush=True);nxt+=15
            if elapsed>=300 and last-info['start_ts']>=300_000_000_000:break
            if elapsed>308:raise TimeoutError('not enough device time')
            time.sleep(.01)
        info.update(end_ts=int(last),wall_eval_s=elapsed,complete=True)
    except BaseException as exc:
        info['failure']=str(exc);raise
    finally:
        s.shutdown();s.worker.join(15);info.update(error=s.error,reader_done=not s.reader.is_alive(),worker_done=not s.worker.is_alive(),wall_end=datetime.now().astimezone().isoformat());save_json(s.path/'F01.json',info)
        if s.obs:
            ts,sim,d,g=zip(*s.obs);np.savez_compressed(s.path/'fixed_roi.npz',ts_ns=np.asarray(ts),ncc=np.asarray(sim),z_m=np.asarray(d),gray=np.asarray(g))
        print('END',info,dict(s.counts),dict(s.observer.counts),flush=True)
    assert info['worker_done'] and info['reader_done'] and not s.error
if __name__=='__main__':main()
