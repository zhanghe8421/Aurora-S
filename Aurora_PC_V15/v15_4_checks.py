"""No live sensor: regression for V15.4 ROI, spatial veto, simulated SDK and GUI."""
import csv,json,time,threading,traceback,tkinter as tk
from fusion import AB,HERE,Config,device,cv,np,Fusion
from v15_4_tank import TankFusion
from v15_4_console import TankApp,TankSession,preview
from stream import Session
import identity_tests

CAL=json.loads((AB/'demo_calibration.json').read_text('utf-8-sig'))['depth_calib']
BOX=(172,88,210,120)
IM=np.full((224,416),80,np.uint8)
IM[88:120,172:210]=np.random.default_rng(12).integers(15,245,(32,38),dtype=np.uint8)
Z=np.ones(IM.shape,np.float32)
OUT=HERE/'results/v15_4';OUT.mkdir(exist_ok=True,parents=True)


def unit():
    assert Session.fusion_cls is Fusion and TankSession.fusion_cls is TankFusion
    for scale in (False,True):
        f=TankFusion();cfg=Config(scale=scale)
        def step(i,g=IM,z=Z):return f.step((i*67_000_000,g,z,CAL),cfg)
        try:
            a=step(1)
            for bad in [(-1,4,20,30),(0,0,30,30),(182,90,192,110)]:
                try:f.select(a,bad)
                except ValueError:pass
                else:raise AssertionError(bad)
                assert f.tid is None
            assert preview(a,BOX)[1] and not preview(a,(1,1,4,4))[1]
            f.select(a,BOX);a=step(2);assert a.m['valid'] and a.m['z_m']==1
            for i,d in enumerate([None,Z*0,Z*np.nan],3):
                a=step(i,z=d);assert a.box and not a.m['valid'] and 'range_m' not in a.m and not preview(a,BOX)[1]
            edge=Z.copy();edge[:,191:]=2
            a=step(6,z=edge);assert not a.m['valid'] and not preview(a,BOX)[1]
            assert step(7).m['valid']
            a=step(8,z=Z*2);assert not a.m['valid'] and 'range_m' not in a.m
            assert step(9).m['valid']
            a=step(10,g=IM*0);assert a.zone=='HOLD' and not a.box and not a.m['valid']
            assert step(11,z=Z*2).state=='CONFIRM'
            a=step(12,z=Z*2);assert a.zone=='HOLD' and not a.m['valid'] and a.state=='RESELECT'
            assert not step(13).box
            f.select(a,BOX);assert step(14).box
            for i in range(15,48):a=step(i,g=IM*0)
            a=step(48);assert a.state=='RESELECT' and not a.box
            f.select(a,BOX);a=step(65);assert a.tid is None and a.zone=='HOLD'
        finally:f.close()
    print('ROI validation, depth holes/edge/jump, occlusion conflict, timeout, stale stream: OK')
    orig=identity_tests.Fusion
    try:
        for cls in [Fusion,TankFusion]:
            identity_tests.Fusion=cls
            for scenario in ('switch','off','conflict','ambiguous','timeout','depth','missing'):
                identity_tests.test_case(scenario)
    finally:identity_tests.Fusion=orig
    print('7 simulated fish regression cases x 2 engines: OK')


def ui():
    dropout=threading.Event();pause=threading.Event()
    def fake(ip,stop,emit):
        emit('device','OFFLINE FAKE');emit('calibration',CAL)
        while not stop.wait(.042):
            if pause.is_set():continue
            ts=time.monotonic_ns();emit('aligned',device.matched(ts,ts,Z*0 if dropout.is_set() else Z,IM,CAL))
    class SimSession(TankSession):
        def __init__(self,*args):super().__init__(*args,source=fake)
    class TestApp(TankApp):session_cls=SimSession
    root=tk.Tk();root.attributes('-alpha',0.0);errors=[]
    root.report_callback_exception=lambda *e:errors.append(''.join(traceback.format_exception(*e)))
    app=TestApp(root,'V154_FAKE_UI');dest=app.s.path
    def wait(fn,timeout=6):
        end=time.monotonic()+timeout
        while time.monotonic()<end:
            root.update();time.sleep(.008)
            assert not errors and not app.s.error,(errors,app.s.error)
            if fn():return
        raise AssertionError((app.s.message,app.s.tip,app.lock['text'],app.valid['text']))
    try:
        wait(lambda:app.shown and app.rect)
        X,Y,W,H=app.rect
        def mouse(event,u,v):
            app.c.event_generate(event,x=X+round((u+.5)*W/416),y=Y+round((v+.5)*H/224))
        mouse('<Button-1>',172,88);mouse('<B1-Motion>',209,119)
        def text():return ''.join(app.c.itemcget(k,'text') for k in app.c.find_withtag('drag') if app.c.type(k)=='text')
        assert '9/9' in text(),text()
        dropout.set();wait(lambda:app.s.view()[0] and not app.s.view()[0][0].preview_depth.any())
        mouse('<B1-Motion>',209,119);assert '9/9' in text()  # frozen-frame alignment
        mouse('<ButtonRelease-1>',209,119);wait(lambda:app.shown and app.shown[0].box and '0/9' in app.valid['text'])
        assert '—' in app.range['text'];dropout.clear();wait(lambda:'1.000' in app.z['text'])
        app.s.sample('1.0');wait(lambda:app.s.trial.last_report,10)
        report=app.s.trial.last_report;assert report['valid']==90 and report['mae_mm']==0
        pause.set();wait(lambda:app.shown is None);assert '—' in app.range['text'] and 'HOLD' in app.zone['text']
        pause.clear();wait(lambda:app.shown);assert app.shown[0].tid is None
    finally:
        app.close();app.s.worker.join();root.destroy()
    with (dest/'frames.csv').open(encoding='utf-8-sig') as fp:rows=list(csv.DictReader(fp))
    assert any(r['track_reason']=='tank_lock' for r in rows) and all(None not in r for r in rows)
    summary=(dest/'框选追踪小结.txt').read_text('utf-8-sig')
    assert 'OFFLINE FAKE' in summary and '有效测点不足' in summary and '锁定帧测距有效' in summary
    print('Tk drag, frozen frame preview, depth dropout, 90 synthetic samples, stale HOLD, resume: OK',dest)
    (OUT/'checks.json').write_text(json.dumps(dict(ui='fake data, no live sensor',run=str(dest),synthetic_sample_count=report['valid'],fish_cases_per_engine=7,roi_modes=['fixed','scale'],result='pass'),ensure_ascii=False,indent=2),encoding='utf8')

if __name__=='__main__':unit();ui()
