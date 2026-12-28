"""Open the standard Guide, ready for an operator-triggered C01. No automatic recording."""
import tkinter as tk, json, time
from v15_6c_console import Guide
root=tk.Tk(); app=Guide(root);root.state('zoomed');root.lift();root.attributes('-topmost',True);root.after(1500,lambda:root.attributes('-topmost',False));root.after(600,root.focus_force)
def check():
    s=app.s;frame=s.view()[0];a=frame[0] if frame else None
    data=dict(time=time.time(),case=app.kind.get(),duration=app.duration.get(),state=root.state(),visible=root.winfo_viewable(),device=s.name,received=s.counts['received'],ready=s.ready,button=str(app.start['state']),cue=app.cue['text'],detail=app.detail['text'],error=s.error,trial=s.active.id if s.active else None,roi=s.roi)
    if a is not None:data['trackers']={k:[v.state,v.depth_m] for k,v in a.outcomes.items()}
    try:(s.path/'guide_status.json').write_text(json.dumps(data,ensure_ascii=False),'utf8')
    except OSError:pass
    root.after(1000,check)
root.after(400,check);root.mainloop()
