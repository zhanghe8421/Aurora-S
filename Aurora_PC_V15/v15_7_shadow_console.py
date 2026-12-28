"""Standalone operator-guided V15.6-B/C experiment. Only this file's main opens a camera."""
import time,os,math,tkinter as tk
from tkinter import messagebox,ttk
from collections import deque
from PIL import Image,ImageTk
import cv2 as cv
from fusion import geometry
from v15_5f_06 import locate,reference
from v15_6c.session import CASES
from v15_7.shadow_session import ShadowSession
BG='#0b1724';PANEL='#162d41';FG='#eaf3f9';CYAN='#57cdf5';GREEN='#59e1b3';GOLD='#ffd078';FONT='Microsoft YaHei UI'

class Guide:
    def __init__(self,root,sim=None):
        self.root=root;self.sim=sim;self.session=None;self.drag=None;self.frame=None;self.rect=None;self.stamp=None;self.auto=True;self.buf=deque(maxlen=6);self.started=time.monotonic();self.last=None
        try:self.ref=reference()
        except (OSError,ValueError,KeyError):self.ref=None
        root.title('Aurora S   /   V15.7 影子对照 · 仅观察'+('   模拟' if sim else ''));root.geometry('1090x730');root.minsize(870,610);root.config(bg=BG)
        def lab(parent,s,size,color=FG):return tk.Label(parent,text=s,bg=BG,fg=color,font=(FONT,-size,'bold'))
        def btn(parent,s,cmd,color=PANEL,fg=FG):
            return tk.Button(parent,text=s,command=cmd,bg=color,fg=fg,activebackground=GOLD,activeforeground=BG,font=(FONT,-15,'bold'),relief='flat',bd=0,padx=12,pady=8)
        top=tk.Frame(root,bg=BG);top.pack(fill='x',padx=14,pady=10)
        lab(top,'AURORA  /  V15.7 SHADOW',19,GREEN).pack(side='left');self.kind=ttk.Combobox(top,state='readonly',width=19,values=[k+' '+v[0] for k,v in CASES.items()],font=(FONT,-15));self.kind.current(0);self.kind.pack(side='left',padx=12)
        self.duration=ttk.Combobox(top,state='readonly',width=7,values=['0.5 秒','1 秒','2 秒','3 秒','4 秒','5 秒'],font=(FONT,-15));self.duration.current(3);self.duration.pack(side='left')
        btn(top,'打开记录',self.folder).pack(side='right');self.reset=btn(top,'重新定位',self.reset_target);self.reset.pack(side='right',padx=9)
        self.cue=lab(root,'正在连接 …',26);self.cue.pack(fill='x',padx=14,ipady=10)
        self.detail=lab(root,'',15);self.detail.pack(fill='x',pady=6)
        foot=tk.Frame(root,bg=BG);foot.pack(side='bottom',fill='x',padx=14,pady=9)
        self.abort=btn(foot,'中止本轮',self.cancel);self.abort.pack(side='right');self.undo=btn(foot,'撤销标记',lambda:self.s.operator_action('undo'));self.undo.pack(side='right',padx=8)
        self.start=btn(foot,'开始记录（空格）',self.go,GREEN,BG);self.start.pack(side='left')
        self.mark=btn(foot,'标记实际场景',lambda:self.s.operator_action('mark'),CYAN,BG);self.mark.pack(side='left',padx=8)
        self.confirm=btn(foot,'确认并观察 6 秒',lambda:self.s.operator_action('confirm'),GOLD,BG);self.confirm.pack(side='left')
        self.note=lab(root,'空格只启动。画面实际就绪后再标记，未确认不会正常结束。',14,GOLD);self.note.pack(side='bottom',fill='x',pady=4)
        self.c=tk.Canvas(root,bg='#050d16',highlightthickness=0,cursor='crosshair');self.c.pack(fill='both',expand=True,padx=14)
        self.c.bind('<Button-1>',self.down);self.c.bind('<B1-Motion>',self.move);self.c.bind('<ButtonRelease-1>',self.up);self.c.bind('<Configure>',lambda e:setattr(self,'stamp',None))
        root.bind('<space>',self.space);root.protocol('WM_DELETE_WINDOW',self.close);self.connect();self.tick()
    def connect(self):
        self.s=ShadowSession(self.sim);self.started=time.monotonic();self.auto=True;self.frame=None;self.stamp=None;self.buf.clear();self.last=None
    def folder(self):os.startfile(str(self.last.path if self.last and not self.s.active else self.s.path))
    def reset_target(self):
        if self.s.active:return
        self.auto=True;self.buf.clear();self.last=None;self.drag=None;self.note.config(text='定位后请核对纸盒。若选框不正确，可手动框选。')
    def space(self,e):
        if not self.s.active:self.go()
        return 'break'
    def go(self):
        if self.s.stop.is_set() and not self.s.worker.is_alive():self.connect();return
        if self.s.active or self.drag or self.last:return
        try:
            trial=self.s.begin(self.kind.get().split()[0],float(self.duration.get().split()[0]))
            for w in (self.kind,self.duration,self.start,self.reset):w.config(state='disabled')
            self.note.config(text=f'{trial.id}  ·  已开始保存图像和深度。请勿重选。')
        except (OSError,ValueError) as exc:self.note.config(text=str(exc))
    def select(self,frame,box):
        try:self.s.select_box(frame[0],frame[2],box)
        except (RuntimeError,ValueError):self.note.config(text='选区需要至少 18×18 像素，包含清晰文字和足够同层深度。请重框。');return
        self.auto=False;self.last=None;self.note.config(text='请先核对两框均跟住 A，再按空格。标记和确认不会改变算法。')
    def down(self,e):
        if self.s.active or not self.frame or not self.rect:return
        p=geometry.to_pixel(e.x,e.y,self.rect,self.frame[0].raw.shape)
        if p:self.drag=(self.frame,p,e.x,e.y);self.auto=False
    def move(self,e):
        if not self.drag:return
        self.c.delete('drag');self.c.create_rectangle(*self.drag[2:],e.x,e.y,outline=GREEN,width=3,tags='drag')
    def up(self,e):
        if not self.drag:return
        frame,(x,y),*_=self.drag;self.drag=None;self.c.delete('drag');self.stamp=None
        p=geometry.to_pixel(e.x,e.y,self.rect,frame[0].raw.shape)
        if p:self.select(frame,(min(p[0],x),min(p[1],y),max(p[0],x)+1,max(p[1],y)+1))
    def draw(self,a):
        w,h=self.c.winfo_width(),self.c.winfo_height();H,W=a.raw.shape[:2];k=min(w/W,h/H);iw,ih=max(1,round(W*k)),max(1,round(H*k));x,y=(w-iw)//2,(h-ih)//2
        self.rect=x,y,iw,ih;self.c.delete('all');self.photo=ImageTk.PhotoImage(Image.fromarray(a.rgb).resize((iw,ih)));self.c.create_image(x,y,anchor='nw',image=self.photo)
        status=[]
        for tag,color,off,label in [('C',CYAN,0,'V15.6-C'),('V15.7','#ff9f68',4,'V15.7')]:
            v=a.outcomes.get(tag);msg='未选择' if v is None else v.state
            if v and v.box:
                u,t,r,b=v.box;self.c.create_rectangle(x+u*iw/W-off,y+t*ih/H-off,x+r*iw/W+off,y+b*ih/H+off,outline=color,width=3)
            if v:msg+=f'  外观 {v.votes}  深度 {v.depth_votes}  {v.reason}'
            status.append(label+'  '+msg)
        self.detail.config(text='      |      '.join(status))
    def done(self,a):
        self.last=a;self.auto=False;self.buf.clear();r=a.meta.get('audit',{})
        result='   '.join(f"{k}：锁定 {v['post_lock']}/{v['post_frames']} 帧，候选 {v['post_candidate']} 帧" for k,v in r.items())
        self.note.config(text=(result if result else '已留档待复核：'+a.reason)+'    ·   '+a.id)
    def cancel(self):
        if self.s.active and messagebox.askyesno('中止本轮','中止的数据只供复核，不会计为正常结束。确定中止？',parent=self.root):
            a=self.s.advance('USER_ABORT');
            if a:self.done(a)
    def tick(self):
        now=time.monotonic();s=self.s;finished=s.advance()
        if finished:self.done(finished)
        active=s.active;f=s.view()[0];color=PANEL
        if not active and now-self.started>600 and not s.stop.is_set():s.shutdown()
        if f and not self.drag:
            self.frame=f;a=f[0]
            if self.stamp!=a.ts:
                self.stamp=a.ts;self.draw(a)
                if self.auto and not active and self.ref is not None and a.preview_depth is not None:
                    box=locate(cv.cvtColor(a.raw,cv.COLOR_BGR2GRAY),a.preview_depth,self.ref);self.buf.append(box)
                    if box and len(self.buf)==6 and len(set(self.buf))==1:self.select(f,box);self.buf.clear()
        if not f:
            self.c.delete('all');self.frame=None;self.drag=None;self.stamp=None;self.detail.config(text=s.error or '等待新画面')
        stage=active.stage if active else 'IDLE';ready=s.ready>=10 and f and not self.last and not self.drag and not self.auto
        if stage=='BASELINE':text=f'准备  {max(1,math.ceil(3-(now-active.start)))}   ·   暂时不要遮挡'
        elif stage=='COVER':text=CASES[active.case][1]+'  ·  '+str(max(1,math.ceil(active.seconds-(now-active.at))));color='#a7313d'
        elif stage=='WAIT':text=CASES[active.case][2]+'，完成后点下方蓝色按钮';color='#0c634e'
        elif stage=='PENDING':text='核对：'+CASES[active.case][3]+'？正确请点黄色确认';color='#73531b'
        elif stage=='OBSERVE':text=f'确认已记录，保持静止  {max(0,math.ceil(6-(now-active.at)))} 秒';color='#0c634e'
        elif s.stop.is_set():text='连接已停，点击重新连接'
        elif self.last:text='本轮已保存 · 下一轮请点重新定位或手动框选 A'
        elif ready:text='两版已锁定   ·   核对试验类型，再按空格'
        else:text='等待原物 A 锁定   ·   可拖框选取文字区域'
        if active:
            self.note.config(text=f'{active.id}   ·   已记录 {len(active.rows)} 帧   ·   本轮最长 120 秒，超时只留档，不评分')
        self.cue.config(text=text,bg=color);reconnect=s.stop.is_set() and not s.worker.is_alive()
        self.start.config(text='重新连接' if reconnect else '开始记录（空格）',state='normal' if reconnect or (ready and not active) else 'disabled')
        self.mark.config(text=CASES[active.case if active else self.kind.get().split()[0]][3],state='normal' if stage=='WAIT' else 'disabled')
        self.confirm.config(state='normal' if stage=='PENDING' and now-active.at>=.5 else 'disabled')
        self.undo.config(state='normal' if stage=='PENDING' else 'disabled');self.abort.config(state='normal' if active else 'disabled')
        self.reset.config(state='disabled' if active else 'normal')
        for w in (self.kind,self.duration):w.config(state='disabled' if active else 'readonly')
        self.timer=self.root.after(35,self.tick)
    def close(self):
        if self.s.active and not messagebox.askyesno('退出','尚未完成本轮。退出将中止并标为待复核，是否退出？',parent=self.root):return
        self.root.after_cancel(self.timer);self.s.advance('WINDOW_CLOSED');self.s.shutdown();self.root.withdraw();self.s.worker.join(10);self.root.destroy()

if __name__=='__main__':
    root=tk.Tk();app=Guide(root);root.mainloop()
