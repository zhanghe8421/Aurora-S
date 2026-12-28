"""No hardware. Test the actual session, event, disk, video and UI paths."""
import sys,tkinter as tk,traceback,tempfile,shutil,time,json,csv
from pathlib import Path
from unittest.mock import patch

from types import SimpleNamespace
import numpy as np,cv2 as cv
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from v15_15_console import Workbench
from v15_15.bench import Demo,Bench,Pair,device,filter_depth,Guard,foreground_mask
from v15_15.protocol import BUILD,TAGS,NEW,HEADER,CASES,check_models,make_models,verify_archive,save,versions
from v15_15.videos import read,SessionVideos,load,Overlay
from v15_15.protocol import FIXED,COVER,NEGATIVE,duration,summarize
OUT=ROOT/'results/v15_15';OUT.mkdir(exist_ok=True,parents=True)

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
    with np.load(path/'selection.npz') as a:trio=Pair(dict(a),meta['roi'],meta['selection'],meta['calibration'],meta['extended'])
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
    m,rr,ims,t,marks=load(path);renderer=Overlay(m,ims.shape[1:],n,marks)
    assert meta['audit']==summarize(rows,meta)
    assert all(q['event']==marks.get(i+1,'') and r['phase']==q['phase'] for i,(q,r) in enumerate(zip(idx,rows)))
    errors=[]
    for file in ('original.mp4','review.mp4'):
        v=cv.VideoCapture(str(path/'video'/file),cv.CAP_FFMPEG);assert v.isOpened()
        try:
            worst=0
            for j,im in enumerate(ims):
                good,pic=v.read();assert good
                ref=im if file=='original.mp4' else renderer.draw(im,rr[j],t[j])
                assert pic.shape==ref.shape
                worst=max(worst,float(cv.absdiff(pic,ref).mean()))
            assert not v.read()[0] and worst<10,(worst,file)
            errors.append(round(worst,3))
        finally:v.release()
    assert (path/'video/play.html').is_file()
    return dict(case=case,path=str(path.relative_to(ROOT)),frames=n,mae=errors,codec=manifest['review']['codec'],audit=meta['audit'])


def gui(cases):
    root=tk.Tk();root.attributes('-alpha',0);errors=[]
    root.report_callback_exception=lambda *e:errors.append(''.join(traceback.format_exception(*e)))
    ui=Workbench(root);s=ui.s;results=[]
    def spin(fn,limit=50):
        wait(lambda:errors or fn(),s,ui,limit);assert not errors,errors
    try:
        assert s.simulated and s.ip=='SIM' and not ui.live
        for case in cases:
            ui.kind.current(list(CASES).index(case));ui.kind.event_generate('<<ComboboxSelected>>');root.update()
            spin(lambda:ui.frame and ui.find['state']=='normal' and ui.rect and ui.rect[2]>200)
            assert ui.case==case and ui.duration.get()==f'{duration(case,3)} 秒'
            assert (str(ui.duration['state'])=='disabled')==(case in FIXED)
            if case=='F01':
                x,y,w,h=ui.rect
                for evt,u,v in [('<Button-1>',189,93),('<B1-Motion>',226,130),('<ButtonRelease-1>',226,130)]:
                    ui.c.event_generate(evt,x=round(x+w*(u+.5)/416),y=round(y+h*(v+.5)/224));root.update()
            else:ui.find.invoke()
            assert s.trio,(case,ui.note['text'])
            spin(lambda:ui.start['state']=='normal',8)
            if case=='F05':assert s.trio.profile.get('witness')
            if case=='F02':ui.space(None)
            else:ui.start.invoke()
            assert s.active,(case,ui.note['text']);tr=s.active
            assert not s.operator_action('confirm')
            spin(lambda:tr.stage=='WAIT' and ui.mark['state']=='normal')
            if case=='F08':
                ui.mark.invoke();spin(lambda:ui.undo['state']=='normal');ui.undo.invoke();spin(lambda:ui.mark['state']=='normal')
            ui.mark.invoke();spin(lambda:ui.confirm['state']=='normal');ui.confirm.invoke()
            spin(lambda:ui.last is tr);spin(lambda:not ui.jobs)
            assert tr.path in ui.videos.finished,(tr.path,ui.videos.status)
            res=audit(tr.path);results.append(res)
            if case=='F09':assert not res['audit'][NEW]['risk']
            if case=='F11':assert all(res['audit'][NEW]['action_zones'][z]>0 for z in ('CENTER','WEAK','STRONG'))
            print(case,tr.id,res['frames'],res['audit'][NEW]['screen'],res['mae'],flush=True)
            save(s.path/'gui_check.json',dict(simulated=True,control=False,results=results))
    finally:
        with patch('tkinter.messagebox.askyesno',return_value=True):ui.close()
    assert not errors and not s.worker.is_alive() and not s.reader.is_alive()
    assert len(results)==len(cases)
    print('PASS',s.path,sum(q['frames'] for q in results),flush=True)

if __name__=='__main__':
    with patch.object(device,'capture',side_effect=AssertionError('no camera')) as cam,patch.object(device,'bind',side_effect=AssertionError('no SDK')) as sdk:
        gui(sys.argv[1].split(',') if len(sys.argv)>1 else list(CASES));cam.assert_not_called();sdk.assert_not_called()
