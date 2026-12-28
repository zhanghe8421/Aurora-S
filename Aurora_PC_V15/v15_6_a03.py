"""Preset only: no change to either tracker. User starts the trial with Space."""
from v15_6_console import Compare,tk
if __name__=='__main__':
    root=tk.Tk();app=Compare(root)
    app.times.set('3 秒');app.choose_time('3 秒')
    app.status.config(text='请确认绿框和蓝框同时锁定纸盒。按空格后准备，红色挡，绿色移开，保持 6 秒。')
    root.mainloop()
