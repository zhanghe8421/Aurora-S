import time,tkinter as tk,threading,traceback,json, numpy as np,sys
from v15_5f_06 import App,OUT,evaluate
from v15_4_checks import CAL,IM,Z
mask=threading.Event()
def sim(ip,stop,emit):
    emit('device','SIMULATED');emit('calibration',CAL)
    while not stop.wait(.069):
        a=IM.copy();z=Z*.4
        if mask.is_set():a[75:130,154:230]=16;z[75:130,154:230]=0
        emit('aligned',(time.monotonic_ns(),a,z,CAL))
root=tk.Tk();root.attributes('-alpha',0.);errors=[];root.report_callback_exception=lambda *args:errors.append(''.join(traceback.format_exception(*args)))
app=App(root,sim);s=app.session
try:
    def wait(fn,sec=10):
        deadline=time.monotonic()+sec
        while time.monotonic()<deadline:
            root.update();time.sleep(.006);assert not errors and not s.error,(errors,s.error)
            if fn():return
        raise AssertionError((app.phase,app.detail['text'],app.status['text'],app.history))
    wait(lambda:app.current and app.rect and app.rect[2]>100)
    X,Y,W,H=app.rect
    for event,u,v in [('<Button-1>',172,88),('<B1-Motion>',209,119),('<ButtonRelease-1>',209,119)]:app.canvas.event_generate(event,x=X+round((u+.5)*W/416),y=Y+round((v+.5)*H/224))
    wait(lambda:app.run['state']=='normal');app.run.invoke();wait(lambda:app.phase=='red');mask.set();wait(lambda:app.phase=='green');mask.clear();wait(lambda:app.round==1,12)
    folder=next(s.path.glob('occlusion_*'));r=json.loads((folder/'trial.json').read_text('utf8'));print('SIM ONLY',folder,r);assert r['plan']['simulated'] and r['result']=='RECOVERED' and .25<r['observed_low_to_return_s']<.85
    with np.load(folder/'raw.npz') as f:assert len(f['ts_ns'])==len(f['rgb'])==len(f['z_m'])==r['frames']
    for case,hide,lock,expected in [('missing',False,True,'REVIEW'),('lost',True,False,'NOT_RECOVERED'),('normal',True,True,'RECOVERED')]:
        d=s.path/case;d.mkdir();rows=[dict(t=i/14,texture=0 if hide and 42<=i<84 else 1,lock=i<42 or (lock and i>=84),iou=1,D0_mm=None,candidate_mm=None) for i in range(168)]
        assert evaluate(rows,dict(release=6,simulated=True),d)['result']==expected
    print('PASS: simulated cue and recovery, missing occlusion, 3s non-recovery, timestamped evidence')
finally:app.close()
