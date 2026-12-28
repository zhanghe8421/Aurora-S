"""Use Tk controls rather than calling begin with a synthetic cover time."""
import sys,time,traceback,tkinter as tk
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v15_12_record import Workbench,UI
from v15_12.check import audit,wait,device,save,OUT,verify_archive,cv
from v15_12.protocol import cues_for,TAGS,NEW
from v15_9_console import Workbench as OriginalButtons


def run():
    root=tk.Tk();root.attributes('-alpha',0);errors=[]
    root.report_callback_exception=lambda *e:errors.append(''.join(traceback.format_exception(*e)))
    ui=Workbench(root);s=ui.s;results=[]
    def spin(fn):
        wait(lambda:errors or fn(),s,ui);assert not errors,errors
    try:
        assert UI in root.title() and s.simulated
        for case,seconds,action in [('E01',10,'button'),('E08',12,'space'),('E02',3,'button')]:
            ui.kind.current(int(case[1:])-1);ui.kind.event_generate('<<ComboboxSelected>>');root.update()
            spin(lambda:ui.frame and ui.find['state']=='normal');assert ui.case==case and ui.duration.get()==f'{seconds} 秒'
            ui.find.invoke();spin(lambda:ui.start['state']=='normal')
            if case!='E02':
                OriginalButtons.go(ui);assert not s.active and '试验类型或时间无效' in ui.note['text']
            if action=='button':ui.start.invoke()
            else:
                ui.c.focus_force();root.update();ui.c.event_generate('<KeyPress-space>');ui.c.event_generate('<KeyRelease-space>');root.update()
            assert s.active,(case,ui.note['text']);tr=s.active;assert tr.seconds==seconds
            spin(lambda:tr.stage=='WAIT' and ui.mark['state']=='normal');ui.mark.invoke();spin(lambda:ui.confirm['state']=='normal');ui.confirm.invoke()
            spin(lambda:ui.last is tr);spin(lambda:not ui.jobs);assert tr.meta['state']=='COMPLETE',(tr.reason,tr.meta.get('audit'))
            rows=verify_archive(tr.path,tr.meta);res=audit(tr.path);ev=tr.meta['events'];a,b=cues_for(case);event={e['event']:e['t_s'] for e in ev}
            assert event[b]-event[a]>=seconds and tr.meta['planned_s']==seconds and tr.path in ui.videos.finished
            assert not errors,errors
            res.update(trigger=action,planned=seconds,actual=round(event[b]-event[a],3));results.append(res)
            print(case,action,seconds,res['actual'],tr.id,flush=True)
    finally:
        with patch('tkinter.messagebox.askyesno',return_value=True):ui.close()
    save(OUT/'fixed_ui.json',dict(simulated=True,ui=UI,trials=results));print('PASS GUI',sum(x['frames'] for x in results))

if __name__=='__main__':
    with patch.object(device,'capture',side_effect=AssertionError('no capture')) as cam,patch.object(device,'bind',side_effect=AssertionError('no SDK')) as sdk:
        run();cam.assert_not_called();sdk.assert_not_called()
