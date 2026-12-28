"""D01 live startup with passive status export. Never label a physical event automatically."""
import time
from collections import deque
import tkinter as tk
import cv2 as cv
import numpy as np
from v15_8_console import Workbench
from v15_8.protocol import BUILD, TAGS, save
from v15_5f_06 import locate, reference

class D01(Workbench):
    def __init__(self,root):
        self.history=deque(maxlen=6);self.seen=None;self.attempt=True;self.recent=None
        try:self.ref=reference()
        except (OSError,ValueError,KeyError):self.ref=None
        super().__init__(root,live=True)
        self.monitor()

    def monitor(self):
        s=self.s;f,rate,out=s.view();a=f[0] if f else None
        if self.drag or self.last or s.active or s.generation or self.case!='D01':self.attempt=False
        if self.attempt and self.ref is not None and a is not None and a.ts!=self.seen:
            self.seen=a.ts
            try:
                gray=cv.cvtColor(a.raw,cv.COLOR_BGR2GRAY)
                box=locate(gray,a.preview_depth,self.ref)
                heat=cv.matchTemplate(gray[34:97,178:264],self.ref,cv.TM_CCOEFF_NORMED)
                _,peak,_,(i,j)=cv.minMaxLoc(heat);self.recent=dict(score=round(peak,3),xy=[178+i,34+j],qualified=bool(box))
                self.history.append(box)
                if box and len(self.history)==6 and all(q and abs(q[0]-box[0])<=1 and abs(q[1]-box[1])<=1 for q in self.history):
                    self.attempt=False;self.select(f,box)
            except (ValueError,cv.error):self.attempt=False
        trial=s.active
        record=dict(time=time.time(),build=BUILD,device=s.name,case=self.case,duration=self.duration.get(),simulated=s.simulated,
                    error=s.error,status=s.message,received=s.counts['received'],fps=round(rate,2),processed_fps=round(out,2),
                    ready=s.ready,box=s.roi,ref=self.recent,frame=int(a.ts) if a else None,shape=list(a.raw.shape) if a else None,
                    tracks={k:dict(state=e.state,z_mm=round(e.depth_m*1000,1) if e.depth_m is not None else None,box=e.box,
                    votes=e.votes,dv=e.depth_votes) for k,e in a.outcomes.items()} if a else {},trial=trial.id if trial else None,
                    phase=trial.stage if trial else 'idle',frames=len(trial.rows) if trial else 0)
        try:save(s.path/'guide_status.json',record)
        except OSError:pass
        self.root.after(150 if self.attempt else 450,self.monitor)

if __name__=='__main__':
    root=tk.Tk();root.state('zoomed');app=D01(root);root.lift();root.mainloop()
