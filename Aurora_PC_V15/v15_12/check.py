"""No hardware. Test the actual session, event, disk, video and UI paths."""
import sys,tkinter as tk,traceback,tempfile,shutil,time,json,csv
from pathlib import Path
from unittest.mock import patch

from types import SimpleNamespace
import numpy as np,cv2 as cv
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from v15_12_console import Workbench
from v15_12.bench import Demo,Bench,Trio,device,filter_depth,Guard,foreground_mask
from v15_12.protocol import BUILD,TAGS,NEW,HEADER,CASES,check_models,make_models,verify_archive,save,versions
from v15_12.videos import read,SessionVideos
OUT=ROOT/'results/v15_12';OUT.mkdir(exist_ok=True,parents=True)

def reject(f):
    try:f()
    except (ValueError,KeyError,TypeError):return
    raise AssertionError('Invalid input accepted')

def wait(fn,s,ui=None,limit=32):
    start=time.monotonic()
    while time.monotonic()-start<limit:
        if ui:ui.root.update()
        if s.error:raise AssertionError(s.error)
        if fn():return
        time.sleep(.01)
    raise TimeoutError((s.ready,s.trio.check if s.trio else None,s.active.stage if s.active else None,ui.note['text'] if ui else None))

def audit(path):
    meta=read(path/'trial.json');assert meta['state']=='COMPLETE',(meta['case'],meta['reason']);assert meta['simulated'] and not meta['control']
    rows=verify_archive(path,meta);n=len(rows);case=meta['case']
    with np.load(path/'selection.npz') as a:trio=Trio(dict(a),meta['roi'],meta['selection'],meta['calibration'],meta['extended'])
    raw=np.memmap(path/'frames.bgr',mode='r',dtype='u1').reshape(n,224,416,3);depth=np.memmap(path/'depth.f32',mode='r',dtype='<f4').reshape(n,224,416)
    for i,r in enumerate(rows):
        a=SimpleNamespace(ts=int(r['ts_ns']),raw=raw[i],preview_depth=filter_depth(depth[i]),cal=meta['calibration'],outcomes={})
        trio.process(a,int(r['skipped_total']))
        for k,v in a.dual.items():
            if k.endswith('_ms'):continue
            assert r[k]==('' if v is None else str(v)),(case,i,k,r[k],v)
    manifest=read(path/'video/video.json');assert manifest['trial']==path.name and manifest['simulated']
    with (path/'video/index.csv').open(encoding='utf-8-sig') as f:idx=list(csv.DictReader(f))
    assert n==len(idx) and all(q['ts_ns']==r['ts_ns'] and r['frame']==q['frame'] for r,q in zip(rows,idx))
    for file in ('original.mp4','review.mp4'):
        v=cv.VideoCapture(str(path/'video'/file),cv.CAP_FFMPEG);assert v.isOpened()
        try:assert sum(1 for _ in iter(lambda:v.read()[0],False))==n
        finally:v.release()
    assert (path/'video/play.html').is_file()
    zones=sorted({r[NEW+'_zone'] for r in rows});a=meta['audit'][NEW]
    if case in ('E02','E03'):assert meta['profile']['action']=='normalize'
    if case=='E07':assert not a['post_lock'] and not a['risk'] and a['active_s']>=3
    if case not in ('E01','E08'):assert rows[-1]['auto_lost'] and rows[-1]['auto_visible']
    print(case,n,meta['profile']['action'],zones,a['screen'],a['restored_frames'],a['post_lock'],a['post_frames'],flush=True)
    return dict(case=case,trial=str(path.relative_to(ROOT)),frames=n,profile=meta['profile'],zones=zones,hints=meta['automatic_hints'],audit=meta['audit'],codec=manifest['review']['codec'])

def simulate(case):
    src=Demo();src.prepare(case);s=Bench(source=src)
    def spin(fn):
        def step():
            end=s.advance()
            if end:raise AssertionError((case,end.reason))
            return fn()
        wait(step,s)
    try:
        spin(lambda:s.view()[0]);s.select_box(s.view()[0],src.roi(case),case=='E07');spin(lambda:s.ready==10 and s.trio.check[0]=='READY')
        tr=s.begin(case,3);spin(lambda:tr.stage=='ACTION');src.act(case)
        spin(lambda:tr.stage=='WAIT');src.reveal(case)
        spin(lambda:time.monotonic()>tr.at+.65);assert s.operator_action('mark');spin(lambda:time.monotonic()>tr.at+.56);assert s.operator_action('confirm')
        wait(lambda:s.advance() is not None,s);assert tr.closed and tr.reason=='COMPLETE',(case,tr.reason)
    finally:s.shutdown();s.worker.join(10)
    videos=SessionVideos(s.path);videos.scan();assert videos.last,(videos.status,(tr.path/'video_error.txt').read_text() if (tr.path/'video_error.txt').exists() else '')
    return audit(tr.path)

def gui():
    root=tk.Tk();root.attributes('-alpha',0);errors=[]
    root.report_callback_exception=lambda *e:errors.append(''.join(traceback.format_exception(*e)))
    ui=Workbench(root);root.geometry('980x650');s=ui.s
    def spin(fn):wait(lambda:errors or fn(),s,ui);assert not errors,errors
    try:
        spin(lambda:ui.frame and ui.rect and ui.rect[2]>200)
        for widget in (ui.kind,ui.start,ui.mark,ui.confirm,ui.abort,ui.undo,ui.play,ui.find,ui.reset,ui.rate):
            assert widget.winfo_ismapped() and widget.winfo_width()+1>=widget.winfo_reqwidth(),(widget,widget.winfo_width(),widget.winfo_reqwidth())
        for i in range(9):ui.kind.current(i);ui.change_case();root.update()
        ui.kind.current(1);ui.change_case();spin(lambda:ui.frame and ui.rect and ui.frame[0].preview_depth[92,200]>.3)
        x,y,w,h=ui.rect
        for ev,u,v in [('<Button-1>',181,85),('<B1-Motion>',234,138),('<ButtonRelease-1>',234,138)]:
            ui.c.event_generate(ev,x=x+round((u+.5)*w/416),y=y+round((v+.5)*h/224))
        spin(lambda:ui.start['state']=='normal');assert s.roi==(181,85,235,139),s.roi
        assert s.trio.profile['action']=='normalize' and s.trio.mask is not None
        for v in ui.layers.values():v.set(False);ui.redraw();root.update();v.set(True)
        with s.cv:
            a=s.view()[0][0];old=a.dual
            for k in TAGS:
                a.dual=old.copy();a.dual.pop(k+'_state');reject(lambda:s.begin('E02'));a.dual=old
            check=s.trio.check;s.trio.check=('RESELECT',.3,.4);reject(lambda:s.begin('E02'));s.trio.check=check
            assert not s.active
        ui.start.invoke();spin(lambda:s.active and s.active.started);tr=s.active
        assert not s.operator_action('confirm');reject(lambda:s.select_box(s.view()[0],s.roi));assert ui.kind.instate(['disabled'])
        spin(lambda:tr.stage=='WAIT');ui.mark.invoke();spin(lambda:ui.undo['state']=='normal');ui.undo.invoke();spin(lambda:ui.mark['state']=='normal');ui.mark.invoke();spin(lambda:ui.confirm['state']=='normal');ui.confirm.invoke();spin(lambda:ui.last is tr)
        assert tr.reason=='COMPLETE',tr.reason
        spin(lambda:not ui.jobs);assert ui.videos.last,ui.videos.status
        for tag in ('USER_ABORT','STREAM_LOST'):
            spin(lambda:ui.frame and ui.frame[0].preview_depth[92,200]>.3 and ui.find['state']=='normal');ui.find.invoke();spin(lambda:ui.start['state']=='normal');ui.start.invoke();spin(lambda:s.active and len(s.active.rows)>=5);bad=s.active
            if tag=='USER_ABORT':
                with patch('tkinter.messagebox.askyesno',return_value=True):ui.abort.invoke()
            else:ui.source.hold=True
            spin(lambda:ui.last is bad);assert bad.reason==tag and bad.meta['state']=='REVIEW',(bad.id,bad.reason)
        assert not errors
    finally:
        with patch('tkinter.messagebox.askyesno',return_value=True):ui.close()
    assert not s.worker.is_alive() and len(ui.videos.finished)==3,ui.videos.status
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'check_V1512_SIM'/tr.id;path.mkdir(parents=True);(path/'frames.csv').write_text(','.join(HEADER[:-1]),encoding='utf8');reject(lambda:verify_archive(path,tr.meta))
    return audit(tr.path)

if __name__=='__main__':
    cv.setNumThreads(1)
    with patch.object(device,'capture',side_effect=AssertionError('camera forbidden')) as cam,patch.object(device,'bind',side_effect=AssertionError('SDK forbidden')) as sdk:
        reject(lambda:Bench());wrong=make_models();wrong[NEW].competition=False;reject(lambda:check_models(wrong,False))
        guard=Guard();assert [guard.update(q,100,100,44,82) for q in [(45,45,55,55),(70,45,80,55),(82,45,91,55),None]]==['CENTER','WEAK','STRONG','HOLD']
        if '--gui' in sys.argv:results=[gui()];name='gui'
        else:
            name='sessions'
            results=[simulate(k) for k in CASES]
        cam.assert_not_called();sdk.assert_not_called();save(OUT/(name+'.json'),dict(simulated=True,fields=len(HEADER),versions=versions(),build=BUILD,sdk_calls=0,trials=results));print('PASS',name,sum(r['frames'] for r in results))
