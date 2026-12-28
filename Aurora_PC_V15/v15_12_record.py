"""UI-only patch. Keep E.1 recording protocol and its source hashes reproducible."""
import argparse,hashlib,tkinter as tk
from tkinter import messagebox
from pathlib import Path
from v15_12_console import Workbench as Original
from v15_12.protocol import duration,save

UI='录制修订 2'

class Workbench(Original):
    def connect(self):
        super().connect()
        self.root.title(self.root.title()+'  |  '+UI if UI not in self.root.title() else self.root.title())
        try:
            save(self.s.path/'launcher.json',dict(ui=UI,file=Path(__file__).name,sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
        except OSError:
            self.s.shutdown();raise

    def go(self):
        # For adjustable tests retain the original field validation. Fixed
        # scenes have no cover duration: let the protocol select 10 or 12 s.
        if self.case not in ('E01','E08') or self.s.stop.is_set():return super().go()
        if self.jobs or self.last or self.drag or self.s.active:return
        try:
            if float(self.duration.get().split()[0])!=duration(self.case,3):
                raise ValueError('固定时长显示异常，请重新选择实验编号')
            self.s.begin(self.case)
            for widget in (self.kind,self.duration,self.reset,self.find,self.start):widget.config(state='disabled')
        except (ValueError,KeyError,TypeError,IndexError,OSError,RuntimeError) as exc:
            self.note.config(text='禁止录制：'+str(exc)[:86])

if __name__=='__main__':
    p=argparse.ArgumentParser();mode=p.add_mutually_exclusive_group();mode.add_argument('--live',action='store_true');mode.add_argument('--sim',action='store_true');args=p.parse_args()
    root=tk.Tk();root.withdraw()
    try:app=Workbench(root,live=args.live)
    except Exception as exc:
        messagebox.showerror('V15.12 自检失败',str(exc),parent=root);root.destroy();raise
    root.deiconify();root.lift();root.mainloop()
