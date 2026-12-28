"""F-02: three non-overlapping SDK connections with independent tracker/filter state."""
import time,json,shutil
from datetime import datetime
import numpy as np
import cv2 as cv
from v15_5f_01 import Live,PROBE,ROI,X,Y,R,B,Config,CompareSession,ROOT,save_json

class Round(Live):
    def __init__(self,i):
        self.obs=[];self.matches=[]
        self.ref=cv.imdecode(np.fromfile(ROOT/'results'/'v15_5'/PROBE/'frame_90.png',np.uint8),0)[Y:B,X:R]
        CompareSession.__init__(self,'192.168.11.1',Config(mode='roi',udcp=False,flow=True,scale=True,predict=False,spatial=True),f'V155F_F02_{i}_40cm')

def stamp():return datetime.now().astimezone().isoformat()

def capture(i,folder):
    s=Round(i)
    meta=dict(id=f'F-02-{i}',run=s.path.name,wall_start=s.start_time,probe=PROBE,roi=ROI,reference_z_m=None,enclosure_mm=400,seconds=60,config=vars(s.cfg),complete=False)
    save_json(folder/f'round{i}.json',meta)
    def wait_for(fn,timeout):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            if s.stop.is_set():raise RuntimeError(s.error or 'unexpected stop')
            f=s.view()[0]
            if f and fn(f[0]):return f
            time.sleep(.005)
        raise TimeoutError((s.message,s.matches[-5:]))
    try:
        a,_,ep=wait_for(lambda a:len(s.matches)>=8 and min(s.matches[-5:])>.78,18)
        meta.update(select_ts=int(a.ts),initial_ncc=s.matches[-1])
        s.change(s.cfg,('select',a,ROI,ep))
        a=wait_for(lambda a:a.state=='LOCK' and a.m['valid'],5)[0];start=time.monotonic()
        meta.update(start_ts=int(a.ts),first_z_mm=a.m['z_m']*1000,device=s.name,wall_start_eval=stamp());save_json(s.path/'F02.json',meta)
        s.archive();next_tick=0
        while True:
            f=s.view()[0];elapsed=time.monotonic()-start
            if s.stop.is_set():raise RuntimeError(s.error or 'SDK stopped')
            if elapsed>68:raise TimeoutError('missing timestamps')
            if f:
                a=f[0];dt=(int(a.ts)-meta['start_ts'])/1e9
                if elapsed>=next_tick:
                    state=dict(round=i,run=s.path.name,elapsed=elapsed,device_s=dt,track=a.state,ncc=s.matches[-1],mm=a.comparison[-1].values,counts=dict(s.observer.counts))
                    save_json(folder/'progress.json',state);print(state,flush=True);next_tick+=10
                if elapsed>=60 and dt>=60:break
            time.sleep(.01)
        meta.update(end_ts=int(a.ts),wall_eval_s=elapsed,complete=True)
    except BaseException as e:
        meta['failure']=str(e);raise
    finally:
        s.shutdown();s.worker.join(15)
        meta.update(error=s.error,reader_done=not s.reader.is_alive(),worker_done=not s.worker.is_alive(),wall_end=stamp())
        save_json(s.path/'F02.json',meta);save_json(folder/f'round{i}.json',meta)
        if s.obs:
            ts,sim,d,g=zip(*s.obs);np.savez_compressed(s.path/'fixed_roi.npz',ts_ns=np.asarray(ts),ncc=np.asarray(sim),z_m=np.asarray(d),gray=np.asarray(g))
        print('closed',s.path,meta,flush=True)
    if s.error or not meta['reader_done'] or not meta['worker_done']:raise RuntimeError('session not safely closed')

if __name__=='__main__':
    if shutil.disk_usage(ROOT).free<1024**3:raise OSError('disk space')
    folder=ROOT/'results'/'v15_5f'/datetime.now().strftime('F02_%Y%m%d_%H%M%S');folder.mkdir(parents=True)
    print(folder,flush=True)
    for i in (1,2,3):
        if i>1:time.sleep(3)
        capture(i,folder)
    print('all SDK sessions finished',flush=True)
