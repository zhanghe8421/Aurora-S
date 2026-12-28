"""Interactive offline viewer; uses archived selection pairs and each real frame in order."""
import tkinter as tk
from tkinter import ttk
from PIL import Image,ImageTk
from replay import data,cv,np,Smart,Guard,ROOT
from v15_5d.stabilizer import Stabilizer
from v15_15.bench import geometry
from v15_15.protocol import CASES
from v15_15.videos import STATES

BG='#101f2e';FG='#eef5ff';AQUA='#7ce3ce';GOLD='#ffca7a';BLUE='#8bcaef'
class Demo:
    def __init__(self,root):
        self.root=root;self.timer=None;self.sources=data.cohort();self.drag=None
        root.title('Aurora S   /   V15.17   ·   实拍离线点选（不连接设备）');root.configure(bg=BG)
        def text(parent,msg,size=14,color=FG):
            return tk.Label(parent,text=msg,bg=BG,fg=color,font=('Microsoft YaHei UI',-size),anchor='w')
        head=tk.Frame(root,bg=BG);head.pack(fill='x',padx=16,pady=12)
        text(head,'V15.17   单击选物',19,AQUA).pack(side='left')
        self.scene=ttk.Combobox(head,state='readonly',width=32,values=[s['key']+'   '+CASES[s['key']][0] for s in self.sources]);self.scene.current(3);self.scene.pack(side='left',padx=12)
        self.scene.bind('<<ComboboxSelected>>',lambda e:self.load())
        for title,cmd in [('重新点选',self.reset),('原人工框',self.manual)]:ttk.Button(head,text=title,command=cmd).pack(side='right',padx=3)
        self.toggle=ttk.Button(head,text='暂停',command=self.pause);self.toggle.pack(side='right',padx=3)
        self.hint=text(root,'',16,GOLD);self.hint.pack(fill='x',padx=16,pady=(0,8))
        self.c=tk.Canvas(root,width=832,height=448,highlightthickness=0,bg='black',cursor='crosshair');self.c.pack(padx=16)
        self.c.bind('<ButtonPress-1>',self.down);self.c.bind('<B1-Motion>',self.move);self.c.bind('<ButtonRelease-1>',self.up)
        self.status=text(root,'',15);self.status.pack(fill='x',padx=16,pady=6)
        text(root,'橙色：输入点或框　蓝色：初始候选　绿色：锁定区域　紫色：估计范围　｜　仅离线观察，非控制指令',13,BLUE).pack(fill='x',padx=16,pady=(0,10))
        root.bind('<space>',lambda e:self.pause());root.protocol('WM_DELETE_WINDOW',self.close);self.load()

    def stop(self):
        if self.timer is not None:self.root.after_cancel(self.timer);self.timer=None
    def close(self):self.stop();self.root.destroy()
    def load(self):
        self.stop();s=self.sources[self.scene.current()];self.meta,self.seed,self.ts,self.frames,_=data.load(s)
        self.fx,self.fy,self.cx,self.cy=geometry.validate(self.meta['calibration'],self.seed[2].shape)
        self.reset()
    def image(self,g):
        self.c.delete('all');self.photo=ImageTk.PhotoImage(Image.fromarray(g).resize((832,448),Image.Resampling.BILINEAR));self.c.create_image(0,0,anchor='nw',image=self.photo)
    def box(self,coords,color,dash=None):
        if coords:self.c.create_rectangle(*(2*v for v in coords),outline=color,width=2,dash=dash)
    def reset(self):
        self.stop();self.idx=0;self.drag=None;self.tr=None;self.toggle.config(state='disabled',text='暂停');self.image(self.seed[1])
        self.hint.config(text='在初选画面单击物体有纹理的正面，或按住左键拖出粗框。')
        self.status.config(text='历史实拍原始帧 · 框选后自动检查并顺序播放；播放中请先点“重新点选”。')
    def manual(self):self.reset();self.begin(self.seed[-1])
    def down(self,e):
        if self.tr is None:self.drag=(e.x,e.y)
    def move(self,e):
        if self.drag:self.c.delete('drag');self.c.create_rectangle(*self.drag,e.x,e.y,outline=GOLD,tags='drag')
    def up(self,e):
        if not self.drag:return
        x,y=self.drag;self.drag=None;self.c.delete('drag')
        if not (0<=e.x<832 and 0<=e.y<448):return
        req=(x//2,y//2) if max(abs(x-e.x),abs(y-e.y))<6 else (min(x,e.x)//2,min(y,e.y)//2,max(x,e.x)//2+1,max(y,e.y)//2+1)
        self.begin(req)
    def begin(self,req):
        self.reset();tr=Smart(extended=self.meta['extended']);self.hint.config(text='正在提取前景并建立候选区域…');self.root.update_idletasks()
        try:tr.select(*self.seed[:3],req)
        except ValueError as exc:
            self.hint.config(text='无法安全选取，请点物体正面中央，或改用手动画框。');self.status.config(text='未锁定 · '+str(exc));return
        self.tr=tr;self.guard=Guard();self.flt=Stabilizer('D7');self.toggle.config(state='normal')
        if len(req)==2:
            x,y=req;self.c.create_oval(2*x-5,2*y-5,2*x+5,2*y+5,outline=GOLD,width=3)
        else:self.box(req,GOLD)
        for q in tr.options:self.box(q['box'],BLUE,(4,4))
        self.hint.config(text=f'候选 {len(tr.options)} 组 · 将用录像开头 10 至 20 帧检查稳定性')
        self.status.config(text='初选画面 · 蓝框为候选，不表示已经锁定');self.timer=self.root.after(700,self.step)
    def pause(self):
        if not self.tr or self.idx>=len(self.ts):return
        if self.timer is None:self.toggle.config(text='暂停');self.step()
        else:self.stop();self.toggle.config(text='继续')
    def step(self):
        self.timer=None;i=self.idx;g,z=self.frames[i];t=int(self.ts[i]);tr=self.tr;e=tr.update(t,g,z);self.idx+=1
        self.image(g)
        for f,col in ((.44,'#f4c062'),(.82,'#ff8279')):
            self.box(((1-f)*208,(1-f)*112,(1+f)*208,(1+f)*112),col,(3,5))
        area=tr.envelope(e.box);self.box(area,'#e5afff',(5,3));self.box(e.box,AQUA)
        zone=self.guard.update(area,g.shape[1],g.shape[0],44,82)
        dep=self.flt.update(t/1e9,e.depth_m*1000 if e.depth_m else None,e.box,e.state=='LOCK',9,self.meta['selection'])
        state='预追踪检查中' if e.state=='PREVIEW' else STATES.get(e.state,e.state)
        label=' · 未提供稳定距离';position=''
        if e.box and dep.state=='OUTPUT':
            x,y,r,b=e.box;zm=dep.mm/10;xm=((x+r-1)/2-self.cx)*zm/self.fx;ym=((y+b-1)/2-self.cy)*zm/self.fy
            label=f' · 光轴深度 {zm:.1f} cm';position=f'　相机坐标 cm：X {xm:+.1f}　Y {ym:+.1f}　Z {zm:.1f}'
        self.hint.config(text=f'{self.meta["case"]}   {i+1}/{len(self.ts)}　{state}　{zone}{label}')
        self.status.config(text=f'候选 {len(tr.options)} 组　预检 {tr.steps} 帧'+position)
        if self.idx<len(self.ts) and e.state!='RESELECT':self.timer=self.root.after(max(1,int((int(self.ts[i+1])-t)/1e6)),self.step)
        else:
            self.toggle.config(state='disabled');self.status.config(text=('追踪结束，需重新选取。' if e.state=='RESELECT' else '回放完成。')+'点“重新点选”返回初选帧。')

if __name__=='__main__':
    cv.setNumThreads(1);root=tk.Tk();app=Demo(root);root.mainloop()
