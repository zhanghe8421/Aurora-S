import tkinter as tk,threading,time,csv,traceback,json
import numpy as np
from v15_4_checks import CAL,Z,IM
from v15_6_console import Compare
from fusion import HERE

mask=threading.Event()
def simulated(ip,stop,emit):
    emit('device','SIMULATED');emit('calibration',CAL)
    while not stop.wait(.067):
        a=IM.copy();z=Z*.4
        if mask.is_set():a[75:130,154:230]=16;z[75:130,154:230]=0
        emit('aligned',(time.monotonic_ns(),a,z,CAL))
root=tk.Tk();root.attributes('-alpha',0.);errors=[];root.report_callback_exception=lambda *args:errors.append(''.join(traceback.format_exception(*args)))
app=Compare(root,simulated);s=app.session
def wait(fn,sec=10):
    deadline=time.monotonic()+sec
    while time.monotonic()<deadline:
        root.update();time.sleep(.006);assert not errors and not s.error,(errors,s.error)
        if fn():return
    raise AssertionError((app.phase,app.detail['text'],app.status['text'],app.history))
try:
    wait(lambda:app.current and app.rect and app.rect[2]>100)
    app.times.set('3 秒');app.choose_time('3 秒');wait(lambda:app.current and app.rect)
    X,Y,W,H=app.rect
    for event,u,v in [('<Button-1>',172,88),('<B1-Motion>',209,119),('<ButtonRelease-1>',209,119)]:app.canvas.event_generate(event,x=X+round((u+.5)*W/416),y=Y+round((v+.5)*H/224))
    wait(lambda:app.run['state']=='normal');assert app.canvas.find_withtag('shadow');app.run.invoke();wait(lambda:app.phase=='red');mask.set();wait(lambda:app.phase=='green');mask.clear();wait(lambda:app.phase=='done',12)
    folder=next(s.path.glob('occlusion_*'));r=json.loads((folder/'trial.json').read_text('utf8'));assert r['plan']['simulated'] and r['result']=='NOT_RECOVERED',r
    with np.load(folder/'raw.npz') as f:ts=f['ts_ns']
finally:app.close()
def load(name):
    with (s.path/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
legacy=load('comparison.csv');new=load('v156_shadow.csv');assert [i['ts_ns'] for i in new]==[i['ts_ns'] for i in legacy]
index={int(i['ts_ns']):i for i in new};trial=[index[k] for k in ts];assert trial[-1]['legacy']=='RESELECT' and trial[-1]['state']=='LOCK'
assert all(not x['aux_candidate_mm'] for x in trial if x['state']!='LOCK');assert any(x['reason']=='restored' for x in trial)
out=dict(simulated=True,frames=len(ts),legacy=trial[-1]['legacy'],v156=trial[-1]['state'],synchronized=len(new),run=s.path.name)
print(out);(HERE/'results/v15_6/gui_test.json').write_text(json.dumps(out,indent=2),'utf8')
