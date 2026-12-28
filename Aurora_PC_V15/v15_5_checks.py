"""No camera access. V15.5 test pattern plus independent replay of saved live depth frames."""
import time, threading, traceback, json, tkinter as tk
import numpy as np
from v15_4_checks import CAL,IM,Z
from v15_5_console import BenchApp,BenchSession,filter_depth
from v15_5_probe import save_json, ROOT
from fusion import depth_roi


def check():
    test=np.array([0,.04,.249,.25,1.,3.,3.01,np.nan,np.inf,-1],np.float32)
    assert np.array_equal(filter_depth(test),[0,0,0,.25,1.,3.,0,0,0,0]) and test[1]>0
    pause=threading.Event(); near=threading.Event();near.set()
    def fake(ip,stop,emit):
        emit('device','FAKE V15.5');emit('calibration',CAL)
        while not stop.wait(.032):
            if not pause.is_set():emit('aligned',(time.monotonic_ns(),IM,Z*.04 if near.is_set() else Z,CAL))
    class Virtual(BenchSession):
        def __init__(self,*args):super().__init__(*args,source=fake)
    class TestApp(BenchApp):session_cls=Virtual
    root=tk.Tk();root.attributes('-alpha',0.0);errors=[]
    root.report_callback_exception=lambda *e:errors.append(''.join(traceback.format_exception(*e)))
    app=TestApp(root,'V155_FAKE_UI');s=app.s
    def wait(fn):
        end=time.monotonic()+9
        while time.monotonic()<end:
            root.update();time.sleep(.009)
            assert not errors and not s.error,(errors,s.error)
            if fn():return
        raise AssertionError((s.message,app.lock['text'],app.valid['text']))
    try:
        wait(lambda:app.shown and app.rect)
        assert not app.shown[0].m['axis']['valid'] and not app.shown[0].preview_depth.any()
        assert np.array_equal(app.shown[0].rgb[:,:,0],IM)
        app.toggle_mask.invoke();assert not app.shade
        app.toggle_mask.invoke();assert app.shade
        X,Y,W,H=app.rect
        def mouse(event,x,y):app.c.event_generate(event,x=X+round((x+.5)*W/416),y=Y+round((y+.5)*H/224))
        mouse('<Button-1>',172,88);mouse('<B1-Motion>',209,119);mouse('<ButtonRelease-1>',209,119)
        wait(lambda:app.shown and app.shown[0].box and '0/9' in app.valid['text'])
        assert '—' in app.z['text']
        near.clear();wait(lambda:'1.000' in app.z['text'])
        for ref in ('nan','4.5','0.04','x'):
            try:s.sample(ref)
            except ValueError:pass
            else:raise AssertionError(ref)
        s.sample('1.0');wait(lambda:s.trial.last_report)
        rep=s.trial.last_report;assert rep['frames']==rep['valid']==90 and rep['mae_mm']==0
        near.set();wait(lambda:app.shown and app.shown[0].box and '—' in app.z['text'])
        pause.set();wait(lambda:app.shown is None);assert 'HOLD' in app.zone['text']
        pause.clear();wait(lambda:app.shown);assert app.shown[0].tid is None
    finally:
        app.close();s.worker.join();root.destroy()
    assert (s.path/'protocol.json').exists() and (s.path/'框选追踪小结.txt').exists()
    print('UI synthetic: pass',s.path)
    folder=ROOT/'results'/'v15_5';result=[]
    for run in sorted(folder.glob('*_track*')):
        if not (run/'session.json').is_file():continue
        cal=json.loads((run/'session.json').read_text('utf8'))['calibration']
        roi=json.loads((run/'selection.json').read_text('utf8'))['roi']
        for path in sorted(run.glob('z_*.npy')):
            z=np.load(path);masked=filter_depth(z)
            assert not np.any(masked[(z>0)&(z<.25)])
            m=depth_roi(masked,cal,roi)
            result.append(dict(run=run.name,frame=path.stem,band_fraction=np.mean(masked>0),fixed_roi_z_m=m.get('z_m')))
    assert result
    save_json(s.path/'v155_checks.json',dict(synthetic='pass',sample_frames=90,replay_fixed_roi=result))
    print('real sparse depth replay, valid fixed region',sum(r['fixed_roi_z_m'] is not None for r in result),'/',len(result))
if __name__=='__main__':check()
