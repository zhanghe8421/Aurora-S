"""No SDK. Exercise Tk and same on-disk contract as real trials, including failures."""
from pathlib import Path
import sys, time, json, traceback, tkinter as tk, csv, threading, tempfile
from unittest.mock import patch
import numpy as np
import cv2 as cv
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from v15_9_console import Workbench
from v15_9.bench import Bench, Demo, Trio, device, filter_depth
from v15_9.protocol import summarize, CASES, TAGS, HEADER, BUILD, verify_archive, check_models, make_models, save
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
OUT=ROOT/'results/v15_9/workbench';OUT.mkdir(parents=True,exist_ok=True)

def wait(fn,limit=14,s=None,ui=None):
    deadline=time.monotonic()+max(limit,20)
    while time.monotonic()<deadline:
        if ui:ui.root.update()
        if s and s.error:raise AssertionError(s.error)
        if fn():return
        time.sleep(.008)
    raise TimeoutError((s.error,s.ready,s.active.stage if s.active else None,ui.note['text'] if ui else '',ui.cue['text'] if ui else ''))


def rejected(fn):
    try:fn()
    except (ValueError,TypeError,KeyError):return
    raise AssertionError('invalid data accepted')


def audit(t):
    p=t.path;meta=json.loads((p/'trial.json').read_text('utf8'));assert meta['state']=='COMPLETE',meta.get('reason')
    assert p.parent.name.endswith('_V159_SIM') and meta['simulated'] and not meta['control']
    rows=verify_archive(p,meta);assert set(meta['audit'])==set(TAGS)
    d7=meta['audit']['V15.9'];assert all('V15.9_state' in r and len(r)==len(HEADER) for r in rows)
    # Verify that the stored seed suffices to reproduce the three tracker streams.
    with np.load(p/'selection.npz') as a:trio=Trio(dict(a),meta['roi'],meta['selection'])
    imgs=np.memmap(p/'frames.bgr',mode='r',dtype='u1').reshape(-1,224,416,3)
    depths=np.memmap(p/'depth.f32',mode='r',dtype='<f4').reshape(-1,224,416)
    for i,r in enumerate(rows):
        f=SimpleNamespace(ts=int(r['ts_ns']),raw=imgs[i],preview_depth=filter_depth(depths[i]),outcomes={});trio.process(f,0)
        for k in TAGS:
            for col in ('ts_ns','state','reason','box','z_m','candidate_mm','re_losses','votes','depth_votes','hits','budget_s','d7'):
                name=k+'_'+col;val=f.dual[name];assert r[name]==('' if val is None else str(val)),(i,name,val,r[name])
    if t.case in ('D08','D09'):
        shadow=meta['audit']['V15.9L']
        assert d7['after_loss_lock']==d7['post_candidate']==0
        assert shadow['active_s']>=3 and not shadow['risk'] and shadow['final_state']=='RESELECT',shadow
        assert shadow['active_s']>d7['active_s']+5
        assert d7['screen']=='有效搜索不足'
        assert any(r['V15.9_state']=='RESELECT' and r['V15.9L_state']=='SEARCH' for r in rows)
        # These disposable in-memory mutations exercise the audit, not the trackers.
        late=dict(meta,confirmation_frame=len(rows)-5)
        assert summarize(rows,late)['V15.9L']['screen']=='有效搜索不足'
        takeover=list(rows);takeover[-1]=dict(rows[-1],**{'V15.9L_state':'LOCK'})
        assert summarize(takeover,meta)['V15.9L']['risk']
        print(t.case,shadow,flush=True)
    if t.case=='D04':assert d7['restored_frames'] and d7['post_lock']==d7['post_frames']
    if t.case=='D09':assert float(rows[next(i for i,r in enumerate(rows) if r['V15.9_state']=='RESELECT')]['arrival_s'])<float(rows[t.confirm-1]['arrival_s'])
    result=dict(case=t.case,trial=str(p.relative_to(ROOT)),frames=len(rows),duration=t.seconds,post_s=round((int(rows[-1]['ts_ns'])-int(rows[t.confirm-1]['ts_ns']))/1e9,3),
                skips=int(rows[-1]['skipped_total'])-int(rows[0]['skipped_total']),replay_pairs=len(TAGS)*len(rows),audit=meta['audit'])
    print(t.case,t.id,len(rows),d7,flush=True);return result


def simulated(case):
    src=Demo();src.prepare(case);s=Bench(source=src)
    def spin(fn):
        def check():
            end=s.advance()
            if end:raise RuntimeError((case,end.reason))
            return fn()
        wait(check,s=s)
    try:
        spin(lambda:s.view()[0]);s.select_box(s.view()[0],(196,101,220,123));spin(lambda:s.ready==10)
        t=s.begin(case,3);spin(lambda:t.stage=='ACTION');src.act(case)
        spin(lambda:t.stage=='WAIT')
        if case=='D09':spin(lambda:time.monotonic()>t.at+3.3)
        src.reveal(case)
        spin(lambda:time.monotonic()>t.at+(3.6 if case=='D09' else .65));assert s.operator_action('mark');spin(lambda:time.monotonic()>t.at+.55);assert s.operator_action('confirm')
        wait(lambda:s.advance() is not None,s=s);assert t.closed
    finally:s.shutdown();s.worker.join(10)
    return audit(t)


def gui():
    root=tk.Tk();root.attributes('-alpha',0);root.geometry('960x620');errors=[]
    root.report_callback_exception=lambda *e:errors.append(''.join(traceback.format_exception(*e)))
    app=Workbench(root);root.geometry('960x620');s=app.s
    def spin(fn):wait(fn,s=s,ui=app);assert not errors,errors
    def ready():spin(lambda:app.start['state']=='normal')
    try:
        spin(lambda:app.frame and app.rect and app.rect[2]>200)
        for w in (app.start,app.confirm,app.undo,app.abort,app.mark,app.kind,app.duration,app.find,app.reset):
            assert w.winfo_ismapped() and w.winfo_width()>=w.winfo_reqwidth()-1,(w,w.winfo_width(),w.winfo_reqwidth())
        for i in range(len(CASES)):app.kind.current(i);app.change_case();root.update()
        assert app.duration.get()=='3 秒';app.kind.current(0);app.change_case()
        spin(lambda:app.frame and app.rect and app.frame[0].preview_depth[110,210]<.31)
        x,y,w,h=app.rect
        for ev,u,v in [('<Button-1>',196,101),('<B1-Motion>',219,122),('<ButtonRelease-1>',219,122)]:
            app.c.event_generate(ev,x=x+round((u+.5)*w/416),y=y+round((v+.5)*h/224))
        ready();assert s.roi==(196,101,220,123),s.roi
        with s.cv:
            a=s.view()[0][0];old=a.dual;
            for k in TAGS:
                a.dual=old.copy();a.dual.pop(k+'_state');rejected(lambda:s.begin('D04'));a.dual=old
            assert s.active is None
        ready();app.start.invoke();spin(lambda:s.active and s.active.started);t=s.active
        assert not s.operator_action('confirm');rejected(lambda:s.select_box(s.view()[0],s.roi));assert app.kind.instate(['disabled'])
        spin(lambda:t.stage=='WAIT');app.mark.invoke();spin(lambda:t.stage=='PENDING' and app.undo['state']=='normal');app.undo.invoke();spin(lambda:t.stage=='WAIT' and app.mark['state']=='normal');app.mark.invoke();spin(lambda:app.confirm['state']=='normal');app.confirm.invoke();spin(lambda:app.last is t)
        assert '记录自检通过' in app.cue['text'] and not s.active
        for k in TAGS:assert t.meta['audit'][k]['post_frames']>0
        with tempfile.TemporaryDirectory() as tmp:
            # Corrupt a disposable header, never a retained recording.
            path=Path(tmp)/'check_V159_SIM'/t.id;path.mkdir(parents=True);(path/'frames.csv').write_text(','.join(HEADER[:-1]),encoding='utf8');rejected(lambda:verify_archive(path,t.meta))
        spin(lambda:app.frame and app.find['state']=='normal');app.find.invoke();ready();app.start.invoke();spin(lambda:s.active and s.active.started);bad=s.active;spin(lambda:app.abort['state']=='normal')
        with patch('tkinter.messagebox.askyesno',return_value=True):app.abort.invoke()
        assert bad.reason=='USER_ABORT' and bad.meta['state']=='REVIEW'
        spin(lambda:app.frame and app.find['state']=='normal');app.find.invoke();ready();app.start.invoke();spin(lambda:s.active and s.active.started);gap=s.active
        app.source.hold=True;spin(lambda:app.last is gap);assert gap.reason=='STREAM_LOST' and gap.meta['state']=='REVIEW',gap.reason
        assert not errors
    finally:
        with patch('tkinter.messagebox.askyesno',return_value=True):app.close()
    assert not s.worker.is_alive();return audit(t)

if __name__=='__main__':
    with patch.object(device,'capture',side_effect=AssertionError('live camera forbidden')) as cam, patch.object(device,'bind',side_effect=AssertionError('SDK forbidden')) as sdk:
        rejected(lambda:Bench());wrong=make_models();wrong['V15.9']=wrong['V15.8'];rejected(lambda:check_models(wrong))
        wrong=make_models();wrong['V15.9'].local=False;rejected(lambda:check_models(wrong))
        if '--gui' in sys.argv:res=[gui()];name='gui'
        else:
            with ThreadPoolExecutor(max_workers=3) as pool:res=list(pool.map(simulated,list(CASES)))
            name='sessions'
        cam.assert_not_called();sdk.assert_not_called()
        save(OUT/(name+'.json'),dict(build=BUILD,simulated=True,sdk_calls=0,fields=len(HEADER),trials=res));print('PASS',name,sum(x['frames'] for x in res))
