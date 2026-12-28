"""Drive the actual Tk event bindings against live data; no screenshots."""
import tkinter as tk
import json,time,traceback
import numpy as np
from console import App,now
from fusion import HERE,engine,cv,depth_roi,device
import console
from stream import Session
from collections import OrderedDict
from datetime import datetime

def run():
    root=tk.Tk(); root.geometry('1150x740');root.attributes('-alpha',0.0);root.overrideredirect(True)
    errors=[];root.report_callback_exception=lambda *e:errors.append(''.join(traceback.format_exception(*e)))
    zmap=OrderedDict()
    def source(ip,stop,emit):
        def tap(key,value):
            if key=='aligned':
                ts,rgb,z,cal=value
                zmap[ts]=(z,cal)
                if len(zmap)>40:zmap.popitem(last=False)
            emit(key,value)
        device.capture(ip,stop,tap)
    console.Session=lambda *args:Session(*args,source=source)
    a=App(root,'UI_CHECK');out={'prescreen':'16-frame local texture, contrast, match uniqueness, valid depth'};dest=a.s.path
    def until(fn,limit=60):
        end=now()+limit
        while now()<end:
            root.update()
            if a.closing:raise RuntimeError('test window closed')
            if errors:raise AssertionError(errors)
            if a.s.error:raise RuntimeError(a.s.error)
            if fn():return
            time.sleep(.01)
        raise AssertionError([a.s.message,a.s.tip,a.lock['text'],a.valid['text']])
    def observe(n):
        seq=[]
        def poll():
            if a.shown and (not seq or seq[-1].ts!=a.shown[0].ts):seq.append(a.shown[0])
            return len(seq)>=n
        until(poll)
        return dict(n=n,lock=sum(r.state=='LOCK' for r in seq),valid=sum(r.m['valid'] for r in seq),
            selected=sum(r.tid is not None for r in seq),enhanced=sum(r.cfg.udcp for r in seq),duration_sensor_s=(seq[-1].ts-seq[0].ts)/1e9)
    try:
        until(lambda:a.shown is not None and a.c.winfo_width()>500)
        assert a.c.find_withtag('axis') and a.shown[0].zone=='HOLD'
        console.simpledialog.askstring=lambda *args,**kw:''
        a.take.invoke();until(lambda:a.s.trial.last_report is not None,15)
        out['axis_trial']={k:v for k,v in a.s.trial.last_report.items() if k!='rows'}
        assert out['axis_trial']['source']=='axis' and out['axis_trial']['frames']==90 and 'mae_mm' not in out['axis_trial']
        out['layout']=[a.root.winfo_width(),a.root.winfo_height(),a.bounds[-1].winfo_rooty()+a.bounds[-1].winfo_height()-a.root.winfo_rooty()]
        # Select by local contrast and template uniqueness, not semantic knowledge.
        sample=[]
        def collect():
            if a.shown and (not sample or a.shown[0].ts!=sample[-1].ts):sample.append(a.shown[0])
            return len(sample)==16
        until(collect)
        refs=[cv.cvtColor(k.raw,cv.COLOR_BGR2GRAY) for k in sample[::3]]
        gray=refs[-1];h,w=gray.shape
        snapshots=[zmap[k.ts] for k in sample[::5]]
        choices=[]
        for y in range(35,h-30,12):
            for x in range(65,w-60,12):
                try: patch=engine.Patch(gray,(x-23,y-18,46,36))
                except ValueError:continue
                checks=[patch.update(g,15) for g in reversed(refs)]
                if any(k[1]!='LOCK' for k in checks):continue
                floor=min(k[2] for k in checks)
                move=max(np.hypot(k[0][0]-x+23,k[0][1]-y+18) for k in checks)
                contrast=cv.Laplacian(patch.ref,cv.CV_32F).std()
                passes=sum(depth_roi(z,cal,(x-23,y-18,x+23,y+18))['valid'] for z,cal in snapshots)
                choices.append((passes*100+min(contrast,30)+min(35,patch.ref.std())-.06*np.hypot(x-w/2,y-h/2)+150*floor-2*move,x,y))
        _,x,y=max(choices);out['test_patch']=[x-23,y-18,x+23,y+18]
        # Screening is deliberately outside the inference loop. Refresh before mouse-down.
        until(lambda:a.shown and now()-a.shown[1]<.2)
        X,Y,W,H=a.rect
        for event,u,v in [('<ButtonPress-1>',x-23,y-18),('<B1-Motion>',x+22,y+17),('<ButtonRelease-1>',x+22,y+17)]:
            a.c.event_generate(event,x=X+round((u+.5)*W/w),y=Y+round((v+.5)*H/h))
        until(lambda:a.shown and a.shown[0].tid is not None,5)
        out['roi_raw']=observe(35)
        if a.shown[0].state=='LOCK':
            assert len(a.c.find_withtag('depth_point'))==9
            a.dots.invoke();until(lambda:not a.c.find_withtag('depth_point'))
            a.dots.invoke();until(lambda:len(a.c.find_withtag('depth_point'))==9)
            console.simpledialog.askstring=lambda *args,**kw:''
            a.take.invoke();until(lambda:a.s.trial.last_report is not None and a.s.trial.last_report.get('source')=='tracker',15)
            out['no_reference']={k:v for k,v in a.s.trial.last_report.items() if k!='rows'}
            assert 'mae_mm' not in out['no_reference'] and out['no_reference']['frames']==90
        a.earlybtn.invoke();until(lambda:a.shown and a.shown[0].cfg.predict)
        a.flowbtn.invoke();until(lambda:a.shown and not a.shown[0].cfg.flow)
        a.flowbtn.invoke();until(lambda:a.shown and a.shown[0].cfg.flow)
        a.enh.invoke();until(lambda:a.shown and a.shown[0].cfg.udcp)
        out['roi_udcp']=observe(40)
        a.enh.invoke();until(lambda:a.shown and not a.shown[0].cfg.udcp);out['roi_after']=observe(35)
        a.enh.invoke();until(lambda:a.shown and a.shown[0].cfg.udcp)
        a.adjust('inner',2);until(lambda:a.shown and a.shown[0].cfg.inner==46)
        a.cancel.invoke();until(lambda:a.shown and a.shown[0].tid is None);assert '—' in a.range['text'] and a.shown[0].zone=='HOLD'
        a.fish.invoke();until(lambda:a.shown and a.shown[0].cfg.mode=='fish');out['fish_udcp']=observe(60)
        a.enh.invoke();until(lambda:a.shown and not a.shown[0].cfg.udcp);out['fish_raw']=observe(30)
        a.roi.invoke();until(lambda:a.shown and a.shown[0].cfg.mode=='roi')
        old=a.s;a.retry.invoke();until(lambda:a.s!=old and a.shown and a.shown[0].tid is None)
        out['reconnect']=a.s.path.name;out['post_reconnect']=observe(15)
        assert not errors
        assert all(out[k]['selected']==out[k]['n'] for k in ('roi_raw','roi_udcp','roi_after'))
        text=json.dumps(out,ensure_ascii=False,indent=2);print(text);(dest/'ui.json').write_text(text,encoding='utf-8')
    finally:
        if not a.closing:a.close()
        a.s.worker.join()
        try:root.destroy()
        except tk.TclError:pass
if __name__=='__main__':run()
