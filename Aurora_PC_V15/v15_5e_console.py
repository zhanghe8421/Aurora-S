"""Aurora S depth comparison. Live is explicit; default demonstration uses local arrays."""
import csv
import json
import time
import tkinter as tk
from tkinter import messagebox
from pathlib import Path
from tkinter import ttk
import numpy as np
from console import BG,PANEL,TEXT,MUTED,GREEN,GOLD,RED,BLUE,FONT
from v15_5_console import BenchApp,BenchSession
from v15_5e_monitor import Monitor,point_grid,stats,NAMES,WINDOW

ROOT=Path(__file__).resolve().parent
COLORS=(BLUE,GOLD,GREEN)
LABELS=('D0 原始','D3 卡尔曼','D7 自适应')
STATES={'OUTPUT':('候选',GREEN),'INIT':('初始化',GOLD),'INVALID':('无有效距离',MUTED),'CAUTION':('存疑 · 仅显示',RED)}


def fmt(value):return '—' if value is None else f'{value:.2f}'


class Dashboard(tk.Canvas):
    def __init__(self,parent):
        super().__init__(parent,height=196,bg=PANEL,highlightthickness=0)
        self.current=None
        self.bind('<Configure>',lambda e:self.render(self.current))

    def render(self,a):
        self.current=a;self.delete('all')
        w,h=self.winfo_width(),self.winfo_height()
        if w<100:return
        def text(x,y,s,color=TEXT,size=14,anchor='w',bold=False):
            self.create_text(x,y,text=s,fill=color,anchor=anchor,font=(FONT,-size,'bold' if bold else 'normal'))
        hist=a.comparison if a is not None else ()
        p=hist[-1] if hist else None
        val=p.values if p else (None,)*3
        state,col=STATES[p.state] if p else ('等待数据',MUTED)
        if a and a.tid is None:state='请先选择目标'
        if p and p.reason=='fast':state+=' · 快速响应'
        left=355 if w>1070 else 308;right=w-226
        for x in (left,right):self.create_line(x,12,x,h-12,fill='#31485c')
        text(13,18,'光轴深度 Z  /  mm',TEXT,15,bold=True)
        text(left-13,18,'D7  '+state,col,13,'e',True)
        for x,label in [(left-133,'当前'),(left-70,'标准差'),(left-10,'最大跳变')]:text(x,46,label,MUTED,12,'e')
        for i,label in enumerate(LABELS):
            count,sd,peak,jumps=stats(hist,i);y=74+i*31
            text(13,y,label,COLORS[i],14,bold=True)
            for x,num in [(left-133,val[i]),(left-70,sd),(left-10,peak)]:
                text(x,y,fmt(num),RED if x==left-10 and jumps else COLORS[i],14,'e',True)
        jumps=sum(q.flags[0] for q in hist[1:]);count=sum(q.values[0] is not None for q in hist)
        text(13,171,f'有效 {count}/{len(hist)}    原始跳变 >10 mm：{jumps} 次',RED if jumps else MUTED,13)
        x0=left+57;x1=right-16;y0=44;y1=153
        text(left+15,18,'同步曲线   /   最近 90 个处理帧',TEXT,14,bold=True)
        text(right-14,18,'● 跳变   ◆ 存疑',GOLD,12,'e')
        data=[v for q in hist for v in q.values if v is not None]
        if data:
            low,high=min(data),max(data);mid=(low+high)/2;span=max(10.,(high-low)*1.18)
            def yy(z):return (y0+y1)/2-(z-mid)*(y1-y0)/span
            for k in [-1,0,1]:
                z=mid+k*span/2;y=yy(z)
                self.create_line(x0,y,x1,y,fill='#32495b');text(x0-5,y,f'{z:.1f}',MUTED,11,'e')
            for i,clr in enumerate(COLORS):
                chain=[]
                for n,q in enumerate(hist):
                    x=x1-(len(hist)-1-n)*(x1-x0)/(WINDOW-1);z=q.values[i]
                    if z is None:
                        if len(chain)>=4:self.create_line(*chain,fill=clr,width=2)
                        chain=[];continue
                    y=yy(z);chain.extend((x,y))
                    if len(chain)==2:self.create_oval(x-2,y-2,x+2,y+2,fill=clr,outline='')
                    if n and q.flags[i]:self.create_oval(x-4,y-4,x+4,y+4,outline=RED,width=2,tags='jump')
                    if i==2 and q.state=='CAUTION':self.create_polygon(x,y-5,x+5,y,x,y+5,x-5,y,fill=GOLD,tags='caution')
                if len(chain)>=4:self.create_line(*chain,fill=clr,width=2)
            text(x0,174,f'窗口跨度 {(hist[-1].ts-hist[0].ts)/1e9:.2f} s',MUTED,12)
            text(x1,174,'当前帧 →',MUTED,12,'e')
        else:text((left+right)/2,99,'框选纸盒上的文字区域后开始对照',MUTED,14,'center')
        text(right+14,18,'九点深度  /  mm',TEXT,14,bold=True)
        pts=point_grid(a.m.get('points',[])) if a else []
        for k in range(9):
            pt=pts[k] if k<len(pts) else {};z=pt.get('z');x=right+43+k%3*69;y=57+k//3*37
            color={'bad':RED,'out':GOLD,'in':GREEN}.get(pt.get('status'),MUTED)
            self.create_rectangle(x-31,y-16,x+31,y+16,outline='',fill=BG,tags='cell')
            text(x,y,'—' if z is None else f'{z*1000:.1f}',color,14,'center',True)
        text(right+14,171,'青 同层     黄 排除     红 无效',MUTED,13)
        if h<195:self.scale('all',0,0,1,h/196)


class CompareSession(BenchSession):
    def __init__(self,*args,source=None,record=None,speed=1.):
        self.observer=Monitor();self.record=record;self.speed=speed;self.final_frame=None
        self.source_name=str(record.name) if record else ('TEST' if source else 'LIVE')
        if record is not None:source=self.replay
        super().__init__(*args,**({'source':source} if source is not None else {}))

    def process(self):
        try:
            self.observer.open(self.path,self.source_name)
            super().process()
        except Exception as exc:
            self.failed(exc);self.reader.join()
        finally:
            self.observer.close()

    def emit(self,key,value):
        if key=='aligned':
            with self.cv:self.observer.remember(value)
        super().emit(key,value)

    def archive(self):
        with self.cv:
            if not self.view()[0] or self.last[0].state!='LOCK':raise ValueError('请先锁定目标')
            self.observer.arm(self.observer.context)

    def change(self,cfg,action=None):
        with self.cv:
            self.observer.cancel('配置或选择变化')
            super().change(cfg,action)

    def replay(self,ip,stop,emit):
        p=self.record
        cal=json.loads((p/'session.json').read_text('utf8'))['calibration']
        roi=json.loads((p/'protocol.json').read_text('utf8'))['roi']
        with np.load(p/'raw.npz',allow_pickle=False) as a:
            ts,images,z=a['ts_ns'],a['bgr'],a['z']
        emit('calibration',cal);emit('device','OFFLINE '+p.name)
        if self.speed==1 and stop.wait(.55):return
        start=time.monotonic()
        for i,t in enumerate(ts):
            if stop.wait(max(0.,(int(t)-int(ts[0]))/1e9/self.speed-(time.monotonic()-start))):return
            emit('aligned',(int(t),images[i][:,:,::-1].copy(),z[i],cal))
            with self.cv:
                deadline=time.monotonic()+3
                while not stop.is_set() and (not self.last or self.last[0].ts!=t):
                    if time.monotonic()>deadline:raise TimeoutError('回放帧未送达')
                    self.cv.wait(.002)
                if stop.is_set():return
                if not i:self.change(self.cfg,('select',self.last[0],roi,self.last[2]))
                if i==len(ts)-1:self.final_frame=self.last

    def view(self):
        if self.record is not None and self.final_frame and not self.error:return self.final_frame,0.,0.
        return super().view()


def clip(label):
    directory=ROOT/'results/v15_5'
    with (directory/'review_20261223_A01_B03/trials.csv').open(encoding='utf-8-sig') as f:
        return directory/next(line['source'] for line in csv.DictReader(f) if line['label']==label)


class CompareApp(BenchApp):
    version='V15.5-E  深度对照'
    def __init__(self,root,record=None,source=None,speed=1.,tag=None):
        self.record=record;self.dashboard=None
        self.session_cls=lambda *a:CompareSession(*a,record=self.record,source=source,speed=speed)
        super().__init__(root,tag or ('V155E_REPLAY' if record else 'V155E_LIVE'))
        root.geometry(f'{min(1450,root.winfo_screenwidth()-38)}x{min(940,root.winfo_screenheight()-85)}')
        root.minsize(960,650)
        self.dashboard=Dashboard(self.c.master.master)
        self.dashboard.pack(side='bottom',fill='x',pady=5,before=self.c.master)
        self.archive_btn=tk.Button(self.take.master,text='存原帧 × 90',command=self.archive,bg=BLUE,fg=BG,
                                   font=(FONT,10),relief='flat',padx=6,pady=4)
        self.archive_btn.pack(side='left',before=self.progress,padx=3)
        self.panel=self.zone.master.master
        self.panel.config(width=224)
        for widget in (self.zone,self.lock,self.targets,self.valid,self.range,self.z,self.az,self.el,self.point):
            widget.pack_configure(pady=1,padx=5)
            widget.config(font=(FONT,-17 if widget in (self.zone,self.range) else -13,'bold' if widget in (self.zone,self.range) else 'normal'))
        for lab in self.bounds:
            for w in lab.master.winfo_children():w.config(font=(FONT,-13));w.pack_configure(pady=1)
        if self.record:
            self.retry.config(text='重新播放')
            for w in [self.roi,self.fish,self.enh,self.skip,self.cancel,self.flowbtn,self.adaptive,self.earlybtn,self.archive_btn]:w.config(state='disabled')
            for lab in self.bounds:
                for w in lab.master.winfo_children():
                    if isinstance(w,tk.Button):w.config(state='disabled')
            self.take.config(state='disabled')
            for event in ['<Button-1>','<B1-Motion>','<ButtonRelease-1>','<Button-3>']:self.c.unbind(event)
            root.unbind('<Escape>')
        # Fit at the minimum size even with Windows display scaling.
        for bar in (self.roi.master,self.take.master):
            for w in bar.winfo_children():
                w.config(font=(FONT,-14))
                if isinstance(w,tk.Button):w.config(pady=3,padx=7,bd=0)
                w.pack_configure(pady=3,padx=3)
        for w in (self.hint,self.note,self.rate,self.info,self.conn):
            w.config(font=(FONT,-13));w.pack_configure(pady=2)
        self.root.bind('<Configure>',self.resize_plot,add='+')
        self.c.master.bind('<Configure>',self.compact)
        if record:
            self.choose=ttk.Combobox(self.roi.master,values=('A01','A02','A03','B01','B02','B03'),
                                     width=5,state='readonly',font=(FONT,-14))
            self.choose.set(record.name[-3:]);self.choose.pack(side='left',before=self.roi,padx=6)
            self.choose.bind('<<ComboboxSelected>>',self.choose_clip)
            self.archive_btn.pack_forget();self.take.pack_forget()
            self.flowbtn.pack_forget();self.adaptive.pack_forget();self.earlybtn.pack_forget()
            self.skip.pack_forget();self.cancel.pack_forget()
        self.resize()

    def choose_clip(self,event):
        self.record=clip(self.choose.get());self.reconnect()

    def resize_plot(self,event):
        if event.widget is self.root:
            desired=149 if event.height<735 else 196
            if int(self.dashboard['height'])!=desired:self.dashboard.config(height=desired)

    def compact(self,event):
        small=event.height<340
        if getattr(self,'small',None)==small:return
        self.small=small
        for w in (self.zone,self.lock,self.targets,self.valid,self.range,self.z,self.az,self.el,self.point):
            big=w in (self.zone,self.range)
            w.config(font=(FONT,-(14 if big else 12) if small else -(17 if big else 13),'bold' if big else 'normal'),pady=0 if small else 1)
            w.pack_configure(pady=0 if small else 1)
        for lab in self.bounds:
            for w in lab.master.winfo_children():w.config(pady=0 if small else 2)

    def sync(self):
        super().sync()
        if self.record:
            self.hint.config(text='A 组 30 cm，B 组 40 cm。左上切换实机记录，自动按原选框追踪；不连接设备。')

    def archive(self):
        try:self.s.archive()
        except (ValueError,OSError) as err:messagebox.showinfo('保存校正图与原始深度',str(err),parent=self.root)

    def fields(self,a):
        super().fields(a)
        if self.dashboard is not None:self.dashboard.render(a)

    def tick(self):
        super().tick()
        if self.closing or self.dashboard is None:return
        if self.record:
            self.choose.config(state='disabled' if self.restarting else 'readonly')
            status='已结束 · 末帧定格' if self.s.final_frame else '回放中'
            self.conn.config(text='离线  '+self.record.name[-3:]+'  /  '+status,fg=GOLD)
            self.take.config(state='disabled')
            self.info.config(text='离线回放  /  不连接相机')
            if self.shown:self.note.config(text='历史实机数据 · 回放帧率不是设备性能。原始斜距和角度未滤波。')
        else:
            obs=self.s.observer
            self.archive_btn.config(state='disabled' if obs.remaining else 'normal')
            self.info.config(text=obs.archive_status+'   ·   仅对照，不控制设备')
            if self.shown and not self.drag:self.note.config(text=self.s.tip or '三路 Z 与九点已同步记录。原帧需单独点击保存；标准采样和斜距仍使用原始测量。')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--live',action='store_true');mode.add_argument('--replay',choices=['A01','A02','A03','B01','B02','B03'],default='B02')
    args=parser.parse_args();root=tk.Tk();app=CompareApp(root,None if args.live else clip(args.replay));root.mainloop()
