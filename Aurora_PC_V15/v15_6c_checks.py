"""Exercise real Tk and processing worker with only a simulated SDK source."""
import tkinter as tk,traceback,time,threading,csv,json
from unittest.mock import patch
import numpy as np
from v15_4_checks import IM,Z,CAL
from v15_6c_console import Guide
from fusion import HERE

mode='A';stop_feed=False
other=np.random.default_rng(77).integers(15,245,(32,38),dtype=np.uint8)
def simulated(ip,stop,emit):
    emit('device','TEST / NO CAMERA');emit('calibration',CAL)
    while not stop.wait(.065):
        if stop_feed:continue
        im=IM.copy();d=Z*.4
        if mode=='empty':im[80:132,155:235]=20;d[80:132,155:235]=0
        if mode=='moved':im[88:120,172:210]=80;im[88:120,178:216]=IM[88:120,172:210]
        if mode=='B':im[88:120,172:210]=other
        emit('aligned',(time.monotonic_ns(),im,d,CAL))

root=tk.Tk();root.attributes('-alpha',0.0);errors=[];root.report_callback_exception=lambda *e:errors.append(''.join(traceback.format_exception(*e)))
app=Guide(root,simulated);s=app.s

def wait(fn,timeout=11):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        root.update();time.sleep(.005)
        assert not errors and not s.error,(errors,s.error)
        if fn():return
    raise AssertionError((app.cue['text'],app.detail['text'],app.note['text'],s.ready,app.s.active))

def start(kind,sec):
    global mode
    mode='A';app.kind.current(kind);app.duration.current(sec);app.reset.invoke();now=time.monotonic();wait(lambda:time.monotonic()>now+.3 and app.frame and app.rect and app.rect[2]>150)
    x,y,w,h=app.rect
    for event,u,v in [('<Button-1>',172,88),('<B1-Motion>',209,119),('<ButtonRelease-1>',209,119)]:app.c.event_generate(event,x=x+round((u+.5)*w/416),y=y+round((v+.5)*h/224))
    wait(lambda:app.start['state']=='normal');app.start.invoke();wait(lambda:s.active and s.active.started)
    a=s.active;assert not s.operator_action('confirm');assert str(app.kind['state'])=='disabled'
    assert all(w.winfo_ismapped() for w in (app.confirm,app.undo,app.abort,app.start,app.mark))
    return a

def check(a):
    p=a.path;meta=json.loads((p/'trial.json').read_text('utf8'));events=[json.loads(x) for x in (p/'events.jsonl').read_text('utf8').splitlines()];rows=list(csv.DictReader((p/'frames.csv').open(encoding='utf-8-sig')))
    assert meta['simulated'] and len(rows)==meta['frames']==meta['persisted']
    assert len(set(r['selection'] for r in rows))==1 and all(r['trial_id']==a.id for r in rows)
    for e in events:
        assert e['trial_id']==a.id and e['ts_ns']==int(rows[e['frame']-1]['ts_ns'])
    layout=json.loads((p/'layout.json').read_text('utf8'))
    stamps=np.fromfile(p/'ts.i64',dtype='<i8');assert list(stamps)==[int(r['ts_ns']) for r in rows]
    im=np.memmap(p/'frames.bgr',mode='r',dtype='uint8').reshape((-1,*layout['bgr_shape']))
    z=np.memmap(p/'depth.f32',mode='r',dtype='<f4').reshape((-1,*layout['depth_shape']))
    assert len(im)==len(z)==len(rows) and np.allclose(z[0],.4) and np.array_equal(im[0,:,:,0],IM)
    for r in rows:
        for k in ['B','C']:
            if r[k+'_state']!='LOCK':assert not r[k+'_candidate_mm']
    if meta['state']=='COMPLETE':
        assert int(rows[-1]['ts_ns'])-int(rows[meta['confirmation_frame']-1]['ts_ns'])>=6e9
        assert len([e for e in events if e['event'] in ('A_VISIBLE','A_MOVED_VISIBLE','EMPTY_VISIBLE','B_VISIBLE') and e['accepted']])==1
    print(a.id,meta['state'],meta['reason'],meta['frames'],meta['audit'],flush=True)
    return dict(id=a.id,case=a.case,frames=len(rows),status=meta['state'],reason=meta['reason'],verdict=meta['audit'])

report=[]
try:
    wait(lambda:app.frame and app.rect);assert not s.operator_action('confirm');root.geometry('870x610')
    for case,seconds,target in [(0,3,'A'),(1,1,'moved'),(2,0,'empty'),(3,0,'B')]:
        a=start(case,seconds);wait(lambda:a.stage=='COVER');mode='empty';wait(lambda:a.stage=='WAIT');mode=target
        if case==0:
            begin=time.monotonic();wait(lambda:time.monotonic()-begin>=6.35)
            assert a.stage=='WAIT' and s.active is a and s.generation==a.selection
        app.mark.invoke();wait(lambda:a.stage=='PENDING' and app.undo['state']=='normal');assert not s.operator_action('confirm');app.undo.invoke();wait(lambda:a.stage=='WAIT' and app.mark['state']=='normal');app.mark.invoke();wait(lambda:app.confirm['state']=='normal');app.confirm.invoke();wait(lambda:a.stage=='OBSERVE');wait(lambda:app.last is a)
        report.append(check(a));assert a.meta['state']=='COMPLETE'
        for k in ('B','C'):
            if case in (0,1):assert a.meta['audit'][k]['screen']=='RETURN_CANDIDATE'
            else:assert a.meta['audit'][k]['post_candidate']==0
        assert not s.operator_action('confirm') and not s.models
    a=start(0,0);a.start-=121;wait(lambda:app.last is a);report.append(check(a));assert a.meta['reason']=='OPERATOR_TIMEOUT' and a.meta['state']=='REVIEW'
    a=start(0,0);stop_feed=True;wait(lambda:app.last is a);report.append(check(a));assert a.meta['state']=='REVIEW'
finally:
    with patch('tkinter.messagebox.askyesno',return_value=True):app.close()
assert len(set(u['id'] for u in report))==6
(HERE/'results/v15_6c/gui.json').write_text(json.dumps(dict(simulated=True,path=s.path.name,trials=report),ensure_ascii=False,indent=2),'utf8');print('PASS offline GUI; no SDK device')
