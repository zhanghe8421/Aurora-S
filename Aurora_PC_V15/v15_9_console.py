"""Aurora V15.9 D protocol. Default entry is simulation; only --live opens SDK."""
import argparse
import math
import os
import time
import tkinter as tk
from tkinter import messagebox, ttk
import cv2 as cv
from PIL import Image, ImageTk
from fusion import geometry
from v15_9.bench import Bench, Demo
from v15_9.protocol import BUILD, CASES, NAMES, PRIMARY as TAGS, SHADOW, observe_s, save

BG='#0b1522'; PANEL='#14283a'; FG='#f0f7fc'; DIM='#a9bed0'; GOLD='#ffd382'
COLORS={'C':'#77c4ff','V15.8':'#edb1ff','V15.9':'#58e0b3'}
FONT='Microsoft YaHei UI'
STATE={'LOCK':'锁定','SEARCH':'搜索','CONFIRM':'确认','VERIFY':'位移复核','RESELECT':'需重选'}


def label(parent,text,size,color=FG,bg=BG,**kwargs):
    return tk.Label(parent,text=text,bg=bg,fg=color,font=(FONT,-size,'bold'),**kwargs)


def button(parent,text,fn,color=PANEL):
    return tk.Button(parent,text=text,command=fn,bg=color,fg=FG if color==PANEL else BG,
                     relief='flat',font=(FONT,-15,'bold'),padx=10,pady=7,bd=0,
                     disabledforeground='#788899',activebackground=GOLD,activeforeground=BG)


def fmt(value,places=2):
    return '—' if value is None else f'{value:.{places}f}'


class Workbench:
    def __init__(self,root,*,live=False,source=None):
        self.root=root;self.live=live;self.source=source if source is not None else (None if live else Demo())
        self.mode='实物采集' if live else '模拟演练 · 不连接设备'
        self.drag=self.rect=self.frame=self.last=self.stamp=None
        root.title(f'Aurora S  |  {BUILD}  |  三算法对照 + 15 秒影子搜索  |  {self.mode}')
        root.configure(bg=BG);root.geometry('1180x745');root.minsize(960,620)
        top=tk.Frame(root,bg=BG);top.pack(fill='x',padx=14,pady=(10,5))
        label(top,BUILD+'   /   '+self.mode,18,COLORS['V15.9'] if live else GOLD).pack(side='left')
        button(top,'打开记录',self.folder).pack(side='right')
        self.reset=button(top,'清除选框',self.clear);self.reset.pack(side='right',padx=6)
        self.find=button(top,'定位纸盒' if live else '选中模拟目标',self.locate);self.find.pack(side='right')
        label(top,'仅观察 · 不控制设备',14,DIM).pack(side='right',padx=12)
        bar=tk.Frame(root,bg=BG);bar.pack(fill='x',padx=14,pady=4)
        self.kind=ttk.Combobox(bar,state='readonly',font=(FONT,-15),width=32,values=[k+'   '+v[0] for k,v in CASES.items()]);self.kind.current(0);self.kind.pack(side='left')
        self.duration=ttk.Combobox(bar,state='readonly',width=8,font=(FONT,-15),values=['0.5 秒','1 秒','2 秒','3 秒','4 秒','5 秒']);self.duration.current(3);self.duration.pack(side='left',padx=8)
        self.kind.bind('<<ComboboxSelected>>',self.change_case)
        self.rate=label(bar,'连接中',14,DIM);self.rate.pack(side='right')
        self.cue=label(root,'等待画面',21,bg=PANEL);self.cue.pack(fill='x',padx=14,pady=6,ipady=7)
        foot=tk.Frame(root,bg=BG);foot.pack(side='bottom',fill='x',padx=14,pady=10)
        self.start=button(foot,'开始记录（空格）',self.go,COLORS['V15.9']);self.start.pack(side='left')
        self.mark=button(foot,'标记实际场景',lambda:self.s.operator_action('mark'),COLORS['C']);self.mark.pack(side='left',padx=8)
        self.confirm=button(foot,'确认并观察 6 秒',lambda:self.s.operator_action('confirm'),GOLD);self.confirm.pack(side='left')
        self.abort=button(foot,'中止本轮',self.cancel);self.abort.pack(side='right')
        self.undo=button(foot,'撤销标记',lambda:self.s.operator_action('undo'));self.undo.pack(side='right',padx=8)
        self.note=label(root,'',14,GOLD);self.note.pack(side='bottom',fill='x',padx=14,pady=3)
        self.diag=label(root,'',15,COLORS['V15.9'],bg=PANEL);self.diag.pack(side='bottom',fill='x',padx=14,pady=5,ipady=6)
        body=tk.Frame(root,bg=BG);body.pack(fill='both',expand=True,padx=14)
        right=tk.Frame(body,bg=BG,width=316);right.pack(side='right',fill='y',padx=(8,0));right.pack_propagate(False)
        self.cards={}
        for k in TAGS:
            card=tk.Frame(right,bg=PANEL);card.pack(fill='both',expand=True,pady=2)
            head=label(card,NAMES[k],17,COLORS[k],PANEL,anchor='w');head.pack(fill='x',padx=9,pady=(5,1))
            detail=label(card,'待框选',14,FG,PANEL,justify='left',anchor='w');detail.pack(fill='x',padx=9)
            self.cards[k]=head,detail
        self.c=tk.Canvas(body,bg='#050b11',highlightthickness=0,cursor='crosshair');self.c.pack(fill='both',expand=True)
        self.c.bind('<Button-1>',self.down);self.c.bind('<B1-Motion>',self.move);self.c.bind('<ButtonRelease-1>',self.up)
        self.c.bind('<Configure>',lambda e:setattr(self,'stamp',None))
        root.bind('<space>',self.space);root.protocol('WM_DELETE_WINDOW',self.close)
        self.connect();self.tick()

    def connect(self):
        self.last=self.frame=self.rect=self.stamp=self.drag=None
        self.s=Bench(live=self.live,source=self.source);self.demo_stage=None
        if isinstance(self.source,Demo):self.source.prepare(self.case)
        self.note.config(text='版本自检通过 · 选择 D 编号，框选 A 的文字区域。试验期间禁止重选。')

    def folder(self):os.startfile(str(self.last.path if self.last and not self.s.active else self.s.path))

    def change_case(self,event=None):
        if not self.s.active:
            self.clear()
            if isinstance(self.source,Demo):self.source.prepare(self.case)


    @property
    def case(self):return self.kind.get().split()[0]

    def clear(self):
        if self.s.active:return
        self.s.clear();self.last=self.drag=self.frame=self.stamp=None
        self.note.config(text='请重新框选原物 A，或点击定位按钮。')

    def locate(self):
        if self.s.active or not self.frame:return
        if not self.live:box=(196,101,220,123)
        else:
            from v15_5f_06 import locate,reference
            a=self.frame[0]
            try:box=locate(cv.cvtColor(a.raw,cv.COLOR_BGR2GRAY),a.preview_depth,reference())
            except (OSError,ValueError,KeyError,cv.error):box=None
        if box:self.select(self.frame,box)
        else:self.note.config(text='原参考位置未找到匹配纸盒，请在画面上手动框选文字。')

    def select(self,f,box):
        try:self.s.select_box(f,box)
        except (ValueError,RuntimeError,cv.error) as exc:
            self.note.config(text='框选未生效，请选至少 18×18 像素、有纹理及深度的区域：'+str(exc)[:46]);return
        self.last=None;self.note.config(text='核对三色框均对准原物 A。连续 10 帧锁定且深度有效后可开录。')

    def down(self,e):
        if self.s.active or not self.frame or not self.rect:return
        p=geometry.to_pixel(e.x,e.y,self.rect,self.frame[0].raw.shape)
        if p:self.drag=self.frame,p,e.x,e.y

    def move(self,e):
        if self.drag:
            self.c.delete('drag');self.c.create_rectangle(*self.drag[2:],e.x,e.y,outline=GOLD,width=2,tags='drag')

    def up(self,e):
        if not self.drag:return
        f,(x,y),*_=self.drag;self.drag=None;self.stamp=None;self.c.delete('drag')
        p=geometry.to_pixel(e.x,e.y,self.rect,f[0].raw.shape)
        if p:self.select(f,(min(x,p[0]),min(y,p[1]),max(x,p[0])+1,max(y,p[1])+1))

    def space(self,event):
        if str(self.start['state'])=='normal':self.go()
        return 'break'

    def go(self):
        if self.s.stop.is_set() and not self.s.worker.is_alive():self.connect();return
        if self.last or self.drag or self.s.active:return
        try:
            self.s.begin(self.case,float(self.duration.get().split()[0]))
            for w in (self.kind,self.duration,self.reset,self.find,self.start):w.config(state='disabled')
        except (ValueError,KeyError,TypeError,OSError,RuntimeError) as exc:self.note.config(text='禁止录制：'+str(exc)[:86])

    def cancel(self):
        if self.s.active and messagebox.askyesno('中止本轮','已录内容保留为待复核，确认中止？',parent=self.root):
            a=self.s.advance('USER_ABORT')
            if a:self.done(a)

    def done(self,a):
        self.last=a;self.demo_stage=None
        if isinstance(self.source,Demo):self.source.prepare(self.case)
        if a.meta['state']=='COMPLETE' and a.case in ('D08','D09'):
            self.note.config(text='确认后：'+'  |  '.join(NAMES[k]+' '+r['screen'] for k,r in a.meta['audit'].items()))
        elif a.meta['state']=='COMPLETE':
            result='   |   '.join(f"{NAMES[k]}  {r['post_lock']}/{r['post_frames']} 帧  再失锁 {r['re_losses']}" for k,r in a.meta['audit'].items())
            self.note.config(text='确认后锁定：'+result)
        else:
            why={'POSSIBLE_TAKEOVER':'可能接管替代物，已留档，请勿删除','INSUFFICIENT_SEARCH':'确认后搜索不足 3 秒，请在替换完成后及时标记'}.get(a.reason,a.reason[:84])
            self.note.config(text='待复核 · '+why)

    def draw(self,a):
        W,H=self.c.winfo_width(),self.c.winfo_height();h,w=a.raw.shape[:2];s=min(W/w,H/h)
        iw,ih=max(1,round(w*s)),max(1,round(h*s));x,y=(W-iw)//2,(H-ih)//2;self.rect=(x,y,iw,ih)
        self.c.delete('all');self.photo=ImageTk.PhotoImage(Image.fromarray(cv.cvtColor(a.raw,cv.COLOR_BGR2RGB)).resize((iw,ih)))
        self.c.create_image(x,y,anchor='nw',image=self.photo)
        row=a.dual
        for j,k in enumerate(TAGS):
            head,info=self.cards[k];e=a.outcomes.get(k)
            if e is None:head.config(text=NAMES[k]+'   待框选');info.config(text='—');continue
            if e.box:
                l,t,r,b=e.box;off=(2-j)*4
                self.c.create_rectangle(x+l*iw/w-off,y+t*ih/h-off,x+r*iw/w+off,y+b*ih/h+off,width=2,outline=COLORS[k])
            state=STATE[e.state] if e.state!='LOCK' or e.depth_m is not None else '仅图像'
            head.config(text=f'{NAMES[k]}   {e.state} · {state}')
            z='—' if e.depth_m is None else f'{e.depth_m*1000:.0f}'
            info.config(text=f"深度 {z} mm   候选 {fmt(row[k+'_candidate_mm'],0)} mm\n外观 {e.votes}   深度票 {e.depth_votes}   再失锁 {row[k+'_re_losses']}\n{e.reason}  ·  {row[k+'_ms']:.1f} ms")
        state=row.get(SHADOW+'_state')
        msg='15 秒影子搜索 · 待框选'
        if state:
            msg=f"15 秒影子：{STATE[state]}   |   V15.9 框尺度 ×{fmt(row['V15.9_box_scale'])}   局部复核：{row['V15.9_inner_reason'] or '—'}   深度修复：{'是' if row['V15.9_repair'] else '否'}"
        self.diag.config(text=msg)

    def tick(self):
        s=self.s;done=s.advance()
        if done:self.done(done)
        a=s.active;stage=a.stage if a else 'IDLE';time0=time.monotonic();f,hz,out=s.view()
        if isinstance(self.source,Demo) and a and stage!=self.demo_stage:
            self.demo_stage=stage
            if stage=='ACTION':self.source.act(a.case)
            if stage=='WAIT':self.source.reveal(a.case)
        if f and isinstance(self.source,Demo) and not a and not s.trio:
            # A completed D04 still has the small, distant target in the mailbox.
            expected=.30 if self.case=='D04' else .40
            if abs(f[0].preview_depth[110,210]-expected)>.005:f=None
        if f and not self.drag:
            self.frame=f
            if self.stamp!=f[0].ts:self.draw(f[0]);self.stamp=f[0].ts
        if not f and not self.drag:
            self.c.delete('all');self.frame=self.stamp=None
            for k,(head,info) in self.cards.items():head.config(text=NAMES[k]);info.config(text='等待新帧')
            self.diag.config(text=s.error or '等待同步图像和深度')
        ready=bool(s.ready>=10 and f and not self.drag and not self.last and not a)
        self.rate.config(text=f'输入 {hz:.1f}   对照 {out:.1f} 帧/秒   跳过 {s.counts["skipped"]}   就绪 {s.ready}/10')
        color=PANEL
        if stage=='BASELINE':text=f'准备 {max(1,math.ceil(3-time0+a.start))} 秒  ·  暂时不要遮挡或移动'
        elif stage=='ACTION':text=CASES[a.case][1]+f'   ·   {max(1,math.ceil(a.seconds-time0+a.at))} 秒';color='#963745'
        elif stage=='WAIT':text=CASES[a.case][2]+'，完成后点蓝色标记';color='#10604f'
        elif stage=='PENDING':text='核对：'+CASES[a.case][3]+'？正确再点黄色确认';color='#77551d'
        elif stage=='OBSERVE':text=f'场景已确认，请保持不动   ·   {max(0,math.ceil(observe_s(a.case)-time0+a.at))} 秒';color='#10604f'
        elif s.stop.is_set():text='输入已停止，请检查设备连接后点左下角重新连接'
        elif self.last:text=('记录自检通过' if self.last.meta['state']=='COMPLETE' else '待复核')+'   ·   '+self.last.id+'   ·   下一轮请重新框选'
        elif ready:text='就绪 · 确认 A 在 '+('30' if self.case=='D04' else '40')+' cm，核对选框后按空格'
        elif not f:text=s.message if self.live else '等待模拟输入'
        elif s.trio:text='等待三版稳定锁定，如需重选请重新框选'
        else:text='请拖框选择 A 的文字区域  ·  '+('初始 30 cm' if self.case=='D04' else '初始 40 cm')
        if a:self.note.config(text=f'{a.id}   ·   已录 {len(a.rows)} 帧   ·   仅记录，不控制   ·   120 秒超时转待复核')
        self.cue.config(text=text,bg=color);reconnect=s.stop.is_set() and not s.worker.is_alive()
        self.start.config(text='重新连接' if reconnect else '开始记录（空格）',state='normal' if reconnect or ready else 'disabled')
        self.mark.config(text=CASES[a.case if a else self.case][3],state='normal' if stage=='WAIT' else 'disabled')
        self.confirm.config(text=f'确认并观察 {observe_s(self.case)} 秒',state='normal' if stage=='PENDING' and time0-a.at>=.5 else 'disabled')
        self.undo.config(state='normal' if stage=='PENDING' else 'disabled');self.abort.config(state='normal' if a else 'disabled')
        self.reset.config(state='disabled' if a else 'normal')
        self.find.config(state='normal' if f and not a else 'disabled')
        self.kind.config(state='disabled' if a else 'readonly');self.duration.config(state='disabled' if a else 'readonly')
        if self.live and time0>=getattr(self,'next_status',0.):
            self.next_status=time0+1
            try:
                save(s.path/'guide_status.json',dict(time=time.time(),build=BUILD,case=self.case,stage=stage,ready=s.ready,
                    device=s.name,message=s.message,error=s.error,received=s.counts['received'],fps=round(hz,2),
                    shape=list(f[0].raw.shape) if f else None,trial=a.id if a else None))
            except OSError:pass
        self.timer=self.root.after(35,self.tick)

    def close(self):
        if self.s.active and not messagebox.askyesno('退出','退出将中止本轮并留档，是否退出？',parent=self.root):return
        self.root.after_cancel(self.timer);self.s.advance('WINDOW_CLOSED');self.s.shutdown();self.root.withdraw();self.s.worker.join(10);self.root.destroy()


if __name__=='__main__':
    parser=argparse.ArgumentParser();mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--live',action='store_true');mode.add_argument('--sim',action='store_true');args=parser.parse_args()
    root=tk.Tk();root.withdraw()
    try:app=Workbench(root,live=args.live)
    except Exception as exc:
        messagebox.showerror('V15.9 自检失败',str(exc),parent=root);root.destroy();raise
    root.deiconify();root.lift();root.mainloop()
