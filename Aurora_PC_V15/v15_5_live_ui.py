"""Bounded real GUI check, no parallel connection, no robot commands."""
import sys, tkinter as tk, time, traceback, json, csv
from v15_5_console import BenchApp
from v15_5_probe import ROOT,save_json,Counter


def run():
    source=sorted((ROOT/'results'/'v15_5').glob('*_track300s'))[-1]
    if not (source/'session.json').exists():raise RuntimeError('上一次现场采样尚未结束')
    x,y,r,b=json.loads((source/'selection.json').read_text('utf8'))['roi']
    root=tk.Tk();root.attributes('-alpha',0.0);errors=[]
    root.report_callback_exception=lambda *e:errors.append(''.join(traceback.format_exception(*e)))
    app=BenchApp(root,'V155_LIVE_UI_CHECK');s=app.s
    print('session',s.path,flush=True)
    def wait(fn,timeout):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            root.update();time.sleep(.006)
            if errors or s.error:raise RuntimeError((errors,s.error))
            if fn():return
        raise TimeoutError((s.message,app.lock['text'],s.tip,app.valid['text']))
    try:
        wait(lambda:app.shown and app.rect,15)
        X,Y,W,H=app.rect
        def mouse(event,u,v):app.c.event_generate(event,x=X+round((u+.5)*W/416),y=Y+round((v+.5)*H/224))
        mouse('<Button-1>',x,y);mouse('<B1-Motion>',r-1,b-1);mouse('<ButtonRelease-1>',r-1,b-1)
        wait(lambda:app.shown and app.shown[0].box,5)
        s.sample('');wait(lambda:s.trial.last_report,16);rep=s.trial.last_report
        assert not rep['aborted'] and rep['frames']==90 and rep['reference_z_m'] is None and 'mae_mm' not in rep
        assert all(.25<=row['z_m']<=3 for row in rep['rows'] if row['z_m'] is not None)
    finally:
        app.close();s.worker.join();root.destroy()
    with (s.path/'frames.csv').open(encoding='utf-8-sig') as fp:rows=list(csv.DictReader(fp))
    assert all(not row['range_m'] and not row['az_deg'] and not row['el_deg'] for row in rows if row['valid']=='0')
    data=dict(device=s.name,reference_z_m=None,source=source.name,selected_roi=[x,y,r,b],counts=dict(s.counts),sample={k:v for k,v in rep.items() if k!='rows'},error=s.error)
    print(data);save_json(s.path/'live_ui_check.json',data)
if __name__=='__main__':run()
