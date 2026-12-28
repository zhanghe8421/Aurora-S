"""Offline regression only: rectified images, original unmasked depth, simulated feed and Tk."""
import csv,json,sys,time,threading,traceback,tkinter as tk
import numpy as np
from v15_5e_console import CompareApp,CompareSession,ROOT,clip
from v15_5e_monitor import stats
from v15_4_checks import CAL,IM,Z
from fusion import Config

OUT=ROOT/'results'/'v15_5e';OUT.mkdir(exist_ok=True)

def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def recorded():
    prior=read(ROOT/'results/v15_5d/traces.csv');scores=[]
    for label in ('A01','A02','A03','B01','B02','B03'):
        ref=[r for r in prior if r['run']==label]
        s=CompareSession('offline',Config(),'V155E_TEST_'+label,record=clip(label),speed=25)
        s.worker.join(15)
        if s.worker.is_alive():s.shutdown();raise TimeoutError(label)
        assert not s.error,s.error
        rows=read(s.path/'comparison.csv');main=read(s.path/'frames.csv')
        assert len(rows)==len(main)==91 and rows[0]['D7_state']=='INVALID' and len(ref)==90
        assert [r['ts_ns'] for r in rows]==[r['ts_ns'] for r in main]
        rows=rows[1:];assert [r['ts_ns'] for r in rows]==[r['ts_ns'] for r in ref]
        assert [r['D7_state'] for r in rows]==[r['D7_state'] for r in ref]
        assert all(bool(r['D7_candidate_mm'])==(r['D7_state']=='OUTPUT') for r in rows)
        diffs={m:max(abs(float(r[m+'_mm'])-float(v[m])) for r,v in zip(rows,ref)) for m in ['D0','D3','D7']}
        assert max(diffs.values())<1.e-5,diffs
        assert all(len([k for k in range(1,10) if row[f'p{k}_mm']])==9 for row in rows)
        assert len(s.final_frame[0].comparison)==90
        rec=dict(label=label,evaluated=len(rows),max_abs_delta_mm=diffs,origin=str(s.path),jumps=s.observer.counts['jumps_D0'],caution=s.observer.counts['CAUTION'])
        scores.append(rec);print(rec,flush=True)
    return scores


def run_gui(replay):
    near,pause,jump=threading.Event(),threading.Event(),threading.Event()
    def fake(ip,stop,emit):
        emit('device','SIMULATED_TEST');emit('calibration',CAL)
        while not stop.wait(.032):
            if not pause.is_set():
                z=Z*(.04 if near.is_set() else 1.04 if jump.is_set() else 1.0);z[0,0]=.08
                emit('aligned',(time.monotonic_ns(),IM,z,CAL))
    root=tk.Tk();root.attributes('-alpha',0.0);errors=[]
    root.report_callback_exception=lambda *e:errors.append(''.join(traceback.format_exception(*e)))
    app=CompareApp(root,record=clip('B02') if replay else None,source=None if replay else fake,speed=5.,tag='V155E_UI_TEST')
    def wait(fn,sec=10):
        end=time.monotonic()+sec
        while time.monotonic()<end:
            root.update();time.sleep(.008)
            assert not errors and not app.s.error,(errors,app.s.error)
            if fn():return
        raise AssertionError((app.s.message,app.s.error,app.note['text']))
    def geometry():
        root.update_idletasks();d=app.dashboard;assert d.winfo_ismapped() and len(d.find_withtag('cell'))==9
        rects={k:[w.winfo_width(),w.winfo_height(),w.winfo_ismapped()] for k,w in [('video',app.c),('plot',d),('lastbutton',app.bounds[-1]),('selector',app.choose) if replay else ('archive',app.archive_btn)]}
        print(rects,flush=True);assert all(v[2] for v in rects.values()) and app.c.winfo_height()>=150
        for i in d.find_all():
            if d.type(i)=='text':
                x,y,r,b=d.bbox(i);assert x>=0 and r<=d.winfo_width() and y>=0 and b<=d.winfo_height(),(d.itemcget(i,'text'),d.bbox(i))
        return rects
    def select():
        X,Y,W,H=app.rect
        for event,u,v in [('<Button-1>',172,88),('<B1-Motion>',209,119),('<ButtonRelease-1>',209,119)]:
            app.c.event_generate(event,x=X+round((u+.5)*W/416),y=Y+round((v+.5)*H/224))
        wait(lambda:app.shown and app.shown[0].state=='LOCK' and app.shown[0].comparison[-1].values[0] is not None)
    s=app.s
    try:
        wait(lambda:app.shown and app.rect)
        if replay:
            wait(lambda:app.shown and len(app.shown[0].comparison)==90 and not s.worker.is_alive())
            wait(lambda:'末帧' in app.conn['text']);assert len(app.dashboard.find_withtag('jump'))==3
            assert len(app.dashboard.find_withtag('caution'))==5
            assert app.take['state']=='disabled'
            dims=geometry();root.geometry('960x650');wait(lambda:app.dashboard.winfo_width()<1000);geometry()
            app.retry.invoke();wait(lambda:app.s is not s and app.shown and app.shown[0].state=='LOCK')
            old=app.s;app.choose.set('A01');app.choose.event_generate('<<ComboboxSelected>>')
            wait(lambda:app.s is not old and app.shown and app.shown[0].state=='LOCK')
            assert app.s.record==clip('A01') and app.shown[0].comparison[-1].values[0]<320

        else:
            dims=geometry();select();assert app.shown[0].comparison[-1].values[0]==1000
            app.toggle_mask.invoke();assert not app.shade
            app.adjust('inner',-2);wait(lambda:app.shown and app.shown[0].cfg.inner==42)
            s.sample('1.0');app.archive_btn.invoke()
            wait(lambda:s.trial.last_report and s.observer.counts['raw_files']==90,14)
            assert s.trial.last_report['valid']==90 and s.trial.last_report['mae_mm']==0
            jump.set();wait(lambda:len(app.dashboard.find_withtag('jump'))>=1);jump.clear()
            near.set();wait(lambda:app.shown and app.shown[0].comparison[-1].state=='INVALID')
            assert app.shown[0].comparison[-1].values==(None,None,None) and '—' in app.z['text']
            near.clear();wait(lambda:app.shown and app.shown[0].comparison[-1].values[0]==1000)
            app.clear();wait(lambda:app.shown and app.shown[0].tid is None);select();pause.set();wait(lambda:app.shown is None)
            assert app.dashboard.current is None
            pause.clear();wait(lambda:app.shown and app.shown[0].tid is None)
    finally:
        app.close();app.s.worker.join(8)
        for token in root.tk.call('after','info'):root.after_cancel(token)
        root.destroy()
    assert not errors and not app.s.worker.is_alive()
    if not replay:
        rows=read(s.path/'comparison.csv');main=read(s.path/'frames.csv')
        assert [r['ts_ns'] for r in rows]==[r['ts_ns'] for r in main]
        saved=[r for r in rows if r['raw_file']];assert len(saved)==90
        for row in saved:
            with np.load(s.path/row['raw_file']) as a:
                assert int(a['ts_ns'])==int(row['ts_ns']) and np.array_equal(a['rgb'],IM) and np.isclose(a['z_m'][0,0],.08)
        assert all(not r['D7_candidate_mm'] for r in rows if r['D7_state']!='OUTPUT')
    print('GUI PASS:',s.path);return dict(path=str(s.path),dimensions=dims)

if __name__=='__main__':
    if 'ui' in sys.argv:
        run_gui(True);run_gui(False);sys.exit(0)
    data=dict(recordings=recorded(),replay_gui=run_gui(True),simulated_live_gui=run_gui(False))
    (OUT/'verification.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),'utf8')
    print('PASS: no live device used')
