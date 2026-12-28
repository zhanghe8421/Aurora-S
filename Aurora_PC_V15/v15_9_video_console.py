"""Video add-on for the frozen V15.9-D.1 bench. No changes to tracking or raw storage."""
import argparse,os,time,tkinter as tk
from tkinter import messagebox
from concurrent.futures import ThreadPoolExecutor
from v15_9_console import Workbench,button,label,GOLD,FG,BG
from v15_9.video_session import SessionVideos

class VideoWorkbench(Workbench):
    def __init__(self,root,**kw):
        self.encoder=ThreadPoolExecutor(max_workers=1,thread_name_prefix='VideoExport')
        self.jobs=[];self.clips=None
        super().__init__(root,**kw)
        root.title(root.title()+'  |  同步录像')
        # The top bar has room even on the 960 px minimum size.
        bar=self.find.master
        self.play=button(bar,'回放本轮',self.replay,GOLD);self.play.pack(side='right',padx=4)
        self.play.config(state='disabled');self.note.config(text='已启用同步录像 · 每轮结束后自动生成原画和对照 MP4')

    def connect(self):
        super().connect();self.clips=SessionVideos(self.s.path)

    def queue_video(self):
        self.jobs.append((self.clips,self.encoder.submit(self.clips.scan)))

    def done(self,a):
        super().done(a);self.queue_video()

    def tick(self):
        super().tick()
        if not hasattr(self,'play'):return
        while self.jobs and self.jobs[0][1].done():
            clips,job=self.jobs.pop(0)
            if job.exception():self.note.config(text='录像导出错误：'+str(job.exception())[:55])
            elif clips.status.startswith('导出失败'):self.note.config(text=clips.status)
        active=self.s.active
        if active:self.note.config(text=f'● 同步录像   {active.id}   ·   {len(active.rows)} 帧   ·   仅记录，不控制设备')
        self.play.config(text='导出中…' if self.jobs else '录像列表',state='normal' if not active and not self.jobs else 'disabled')

    def replay(self):
        os.startfile(str(self.s.path/'videos.html'))

    def close(self):
        super().close()
        # If the operator cancelled the close dialog, the UI is still active.
        try:
            if self.root.winfo_exists():return
        except tk.TclError:pass
        self.queue_video();self.encoder.shutdown(wait=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--live',action='store_true');mode.add_argument('--sim',action='store_true');args=parser.parse_args()
    root=tk.Tk();root.withdraw()
    try:app=VideoWorkbench(root,live=args.live)
    except Exception as exc:
        messagebox.showerror('V15.9 录像工作台启动失败',str(exc),parent=root);root.destroy();raise
    root.deiconify();root.lift();root.mainloop()
