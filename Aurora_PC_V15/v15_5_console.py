"""Optional V15.5 bench UI. The distance window is an experiment setting only."""
import tkinter as tk
from copy import copy
import numpy as np
from v15_4_console import TankApp,TankSession
from v15_5_live import LO,HI
from v15_5_probe import save_json
from console import GREEN, BG, GOLD, FONT


def filter_depth(z):
    if z is None:return None
    return np.where((z>=LO)&(z<=HI),z,0).astype(z.dtype,copy=False)


class BenchSession(TankSession):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        save_json(self.path/'protocol.json',{
            'version':'15.5','z_band_m':[LO,HI],'applied':'before ROI sampling and spatial checks',
            'note':'试验窗口，不是设备额定量程。窗外值作无效处理；误差仅对筛后输出统计，请同时报告有效率。'})

    def emit(self,key,value):
        if key=='aligned':
            t,rgb,z,c=value
            value=t,rgb,filter_depth(z),c
        super().emit(key,value)

    def sample(self,text):
        if text.strip():
            try: ref=float(text)
            except ValueError:raise ValueError('请输入米数，没有可靠参考值时留空') from None
            if not LO<=ref<=HI:raise ValueError(f'本次实验只统计 {LO}～{HI} 米范围，窗外距离请勿作为基准')
        super().sample(text)


class BenchApp(TankApp):
    version='V15.5 实物验证'
    session_cls=BenchSession
    shade=True

    def __init__(self,root,tag='BENCH_V155_LIVE'):
        super().__init__(root,tag)
        self.toggle_mask=tk.Button(self.take.master,text='深度提示：开',command=self.switch,
                font=(FONT,10),bg=GREEN,fg=BG,relief='flat',padx=6,pady=4)
        self.toggle_mask.pack(side='left',before=self.take,padx=4,pady=4)

    def switch(self):
        self.shade=not self.shade
        self.toggle_mask.configure(text='深度提示：'+('开' if self.shade else '关'),bg=GREEN if self.shade else GOLD)
        self.stamp=None;self.sync()

    def sync(self):
        super().sync()
        if self.cfg.mode=='roi':
            hint='紫色：无深度或超窗，尽量避开。' if self.shade else '提示已隐藏，深度筛选仍生效。'
            self.hint.configure(text=f'实验深度窗 {LO}～{HI} 米。{hint}  左键框选图案平面，右键取消。黄框弱跟随，红框强跟随。')
        else:self.hint.configure(text=f'实验深度窗 {LO}～{HI} 米。左键点选非重叠鱼框。右键取消。跨号恢复可能误锁。')

    def draw(self,a):
        z=getattr(a,'preview_depth',None)
        if self.shade and z is not None:
            # A display-only copy. Do not tint tracking input or the selected template.
            a=copy(a); a.rgb=a.rgb.copy();bad=z<=0
            a.rgb[bad]=(a.rgb[bad].astype(np.uint16)*3+np.array([170,55,211],np.uint16)*2)//5
        super().draw(a)

if __name__=='__main__':
    root=tk.Tk(); BenchApp(root); root.mainloop()
