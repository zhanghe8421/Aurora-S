"""New entry point; the standard V15 workbench keeps its original tracker."""
import tkinter as tk
from console import App, GREEN, GOLD, FONT
from stream import Session
from fusion import depth_roi, geometry
from v15_4_tank import TankFusion
from v15_4_summary import summarize


class TankSession(Session):
    fusion_cls = TankFusion

    def process(self):
        super().process()  # Both the frame log and session metadata are now closed.
        try:
            (self.path/'框选追踪小结.txt').write_text(summarize(self.path),encoding='utf-8-sig')
        except (OSError,ValueError,KeyError) as exc:
            print('会话小结未生成，请检查 frames.csv 和 session.json：',exc)


def preview(a, box):
    x,y,r,b = box
    if min(r-x,b-y)<12:
        return '请扩大到至少 12 × 12 像素', False
    m = depth_roi(a.preview_depth, a.preview_cal, box)
    n = sum(p['status']!='bad' for p in m.get('points',[]))
    if not m.get('points'):
        return '仅二维追踪 · '+m['reason'], False
    if m['valid']:
        return f"同层 {m['support']}/{m['samples']} · 松开后追踪", True
    return f"可用 {n}/{m['samples']} · "+m['reason'], False


class TankApp(App):
    version = 'V15.4 水箱版'
    session_cls = TankSession

    def move(self,e):
        super().move(e)
        if not self.drag:
            return
        (a,_,_), (x,y), *_ = self.drag
        X,Y,W,H = self.rect
        u,v = geometry.to_pixel(max(X,min(X+W-1,e.x)), max(Y,min(Y+H-1,e.y)), self.rect, a.raw.shape)
        box = min(x,u),min(y,v),max(x,u)+1,max(y,v)+1
        msg,ok = preview(a,box)
        c=self.c
        y0=Y+H-35 if e.y<Y+H/2 else Y+5
        c.create_rectangle(X+3,y0,X+min(400,W-3),y0+30,fill='#0b1520',outline='',tags='drag')
        c.create_text(X+10,y0+15,text=msg,anchor='w',font=(FONT,10,'bold'),fill=GREEN if ok else GOLD,tags='drag')

    def fields(self,a):
        super().fields(a)
        if a and a.box and a.cfg.mode=='roi' and a.m.get('reason')=='有效测点不足':
            usable=sum(p['status']!='bad' for p in a.m.get('points',[]))
            self.valid.config(text=f'有效点 {usable}/9 · 请重框纹理面')


if __name__=='__main__':
    root=tk.Tk()
    app=TankApp(root,'TANK_V154_LIVE')
    root.mainloop()
