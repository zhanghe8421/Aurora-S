"""Four independent local previews. Only the selected source goes to Engine."""
from concurrent.futures import ThreadPoolExecutor
import time
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
from engine import ROOT,TANK,SEQUENCES,FISH_FRAMES,fish_frame,cv,Path

RAW=ROOT/'sim/data/underwater_pool/raw'
TITLES={TANK:'水箱模拟 · A7 / B2 标牌',
        str(RAW/'14490_tank_with_fish_and_marine_flora.mp4'):'水族箱 · 水草与游鱼',
        str(RAW/'19494_purple_aquarium_with_small_fish.mp4'):'水族箱 · 紫光小鱼',
        str(RAW/'22045_sharks_in_large_tank.mp4'):'大型水族箱 · 鲨鱼'}
TANKS=list(TITLES)
FISHES=list(SEQUENCES)
TITLES.update({k:'实拍鱼群 · '+v[0] for k,v in SEQUENCES.items()})
GROUPS={'混合':TANKS[:2]+FISHES[:2],'水箱':TANKS,'鱼群':FISHES}
BG='#0b141f'; PANEL='#132334'; MUTED='#9bb4c8'; CYAN='#4ae0ce'; BTN='#23394d'; INK='#eaf5ff'

class Reader:
    def __init__(self,source):
        self.source=source
        self.cap=None
        self.pos=0
        self.fps=25.
        self.total=FISH_FRAMES

    def read(self,seconds):
        if self.source not in SEQUENCES and self.cap is None:
            self.cap=cv.VideoCapture(self.source)
            self.fps=self.cap.get(cv.CAP_PROP_FPS)
            self.total=int(self.cap.get(cv.CAP_PROP_FRAME_COUNT))
            if not self.cap.isOpened() or not 0<self.fps<1000 or self.total<=0:
                raise ValueError('无法预览该录像')
        n=int(seconds*self.fps)%self.total
        if self.cap is None:
            im=fish_frame(self.source,n,small=True)
        else:
            if n<self.pos or n-self.pos>20:
                self.cap.set(cv.CAP_PROP_POS_FRAMES,n)
            else:
                for _ in range(self.pos,n):self.cap.grab()
            ok,im=self.cap.read()
            if not ok:raise ValueError('视频解码失败')
            self.pos=n+1
        h,w=im.shape[:2]
        k=min(1,768/w,432/h)
        if k<1:im=cv.resize(im,(max(1,round(w*k)),max(1,round(h*k))))
        return n,Image.fromarray(cv.cvtColor(im,cv.COLOR_BGR2RGB))

    def close(self):
        if self.cap is not None:self.cap.release()
        self.cap=None

class Tile:
    def __init__(self,g,i,button,label,strip):
        self.g=g
        self.reader=self.job=self.image=self.photo=None
        self.error=False
        box=strip(g.grid,PANEL)
        box.grid(row=i//2,column=i%2,padx=5,pady=5,sticky='nsew')
        head=strip(box);head.pack(fill='x',padx=9,pady=4)
        label(head,f'{i+1:02d}',14,CYAN,True).pack(side='left',padx=(2,10))
        self.title=label(head,'',15,INK,True);self.title.pack(side='left')
        self.menu_btn=button(head,'换片 ▾',self.menu);self.menu_btn.configure(padx=9,pady=3)
        self.menu_btn.pack(side='right')
        self.clock=label(head,'',13,MUTED);self.clock.pack(side='right',padx=12)
        self.bar=tk.Canvas(box,bg=BTN,height=3,highlightthickness=0)
        self.bar.pack(side='bottom',fill='x')
        self.canvas=tk.Canvas(box,bg='#040c14',width=1,height=1,highlightthickness=0,cursor='hand2')
        self.canvas.pack(fill='both',expand=True)
        self.canvas.bind('<Configure>',lambda _:self.paint())
        self.canvas.bind('<Button-1>',lambda _:self.enter())
        self.title.configure(cursor='hand2');self.title.bind('<Button-1>',lambda _:self.enter())

    def menu(self):
        if hasattr(self,'popup'):self.popup.destroy()
        self.popup=m=tk.Menu(self.g.frame,tearoff=False,font=('Microsoft YaHei UI',-14))
        for src,text in TITLES.items():
            m.add_command(label=text,command=lambda s=src:self.set_source(s))
        m.add_separator();m.add_command(label='选择本地录像…',command=self.local)
        b=self.menu_btn
        try:m.tk_popup(b.winfo_rootx()-120,b.winfo_rooty()+b.winfo_height())
        finally:
            if not self.g.closed:m.grab_release()

    def local(self):
        path=filedialog.askopenfilename(parent=self.g.frame,title='选择预览录像',filetypes=[('视频','*.mp4 *.avi *.mov *.mkv *.m4v *.ts *.wmv'),('所有文件','*.*')])
        if path and not self.g.closed:self.set_source(path)

    def discard(self):
        if self.reader:
            old=self.reader
            if self.job:self.job.add_done_callback(lambda _:old.close())
            else:old.close()
        self.job=self.reader=None

    def set_source(self,src):
        self.discard()
        self.reader=Reader(src)
        self.start=self.g.elapsed()
        self.due=self.start
        self.n=-1;self.error=False
        self.image=self.photo=None
        self.title.configure(text=TITLES.get(src,Path(src).name[:18]))
        self.clock.configure(text='载入中')
        self.paint()

    def enter(self):
        if self.image is None or self.error:return
        src=self.reader.source
        self.g.app.leave_gallery(src,'fish' if src in SEQUENCES else 'roi')

    def update(self,now):
        if self.error:return
        if self.job and self.job.done():
            try:
                self.n,self.image=self.job.result()
                self.clock.configure(text=f'{self.n/self.reader.fps:04.1f} / {self.reader.total/self.reader.fps:04.1f} s')
            except Exception:
                self.error=True;self.image=None;self.clock.configure(text='读取失败')
            self.job=None;self.paint()
        if not self.job and not self.error and (self.n<0 or (self.g.playing and now>=self.due)):
            self.job=self.g.pool.submit(self.reader.read,0 if self.n<0 else max(0,now-self.start))
            self.due=now+1/12

    def paint(self):
        c=self.canvas;w,h=c.winfo_width(),c.winfo_height()
        c.delete('all');self.bar.delete('all')
        if self.image is None:
            c.create_text(w//2,h//2,text='无法预览，请点右上角换片' if self.error else '正在读取录像…',fill=MUTED,font=('Microsoft YaHei UI',-14))
            return
        iw,ih=self.image.size;k=min(w/iw,h/ih)
        self.photo=ImageTk.PhotoImage(self.image.resize((max(1,round(iw*k)),max(1,round(ih*k))),Image.Resampling.BILINEAR))
        c.create_image(w//2,h//2,image=self.photo)
        self.bar.create_rectangle(0,0,w*(self.n+1)/self.reader.total,3,width=0,fill=CYAN)

class Gallery:
    def __init__(self,app,button,label,strip):
        self.app=app
        self.closed=False
        self.pool=ThreadPoolExecutor(4,thread_name_prefix='preview')
        self.playing=True
        self.base=0.;self.origin=time.monotonic()
        self.frame=strip(app.root,BG);self.frame.place(x=0,y=0,relwidth=1,relheight=1);self.frame.lift()
        head=strip(self.frame);head.pack(fill='x',padx=18,pady=(12,7))
        label(head,'水下视觉工作台',21,INK,True).pack(side='left')
        label(head,'   /   多画面',15,CYAN,True).pack(side='left',padx=(0,26))
        self.buttons={}
        for group in GROUPS:
            b=button(head,group,lambda key=group:self.group(key));b.pack(side='left',padx=3);self.buttons[group]=b
        self.back=button(head,'返回单画面',app.leave_gallery);self.back.pack(side='right')
        self.perf_btn=button(head,'实时 / 性能',app.performance);self.perf_btn.pack(side='right',padx=8)
        foot=strip(self.frame);foot.pack(side='bottom',fill='x',padx=18,pady=(6,12))
        self.pause_btn=button(foot,'全部暂停',self.toggle,True);self.pause_btn.pack(side='left')
        self.replay_btn=button(foot,'全部重播',self.replay);self.replay_btn.pack(side='left',padx=9)
        label(foot,'点击画面从首帧进入追踪    ·    水箱拖框，鱼群点选绿色框',14,INK).pack(side='left',padx=8)
        label(foot,'原图循环预览   /   空格暂停',13,MUTED).pack(side='right')
        self.grid=strip(self.frame);self.grid.pack(fill='both',expand=True,padx=12)
        for i in range(2):
            self.grid.rowconfigure(i,weight=1,uniform='r');self.grid.columnconfigure(i,weight=1,uniform='c')
        self.tiles=[Tile(self,i,button,label,strip) for i in range(4)]
        self.group(app.layout)
        self.timer=self.frame.after(1,self.tick)

    def elapsed(self):return self.base+(time.monotonic()-self.origin if self.playing else 0.)

    def toggle(self):
        self.base=self.elapsed();self.origin=time.monotonic();self.playing=not self.playing
        self.pause_btn.configure(text='全部暂停' if self.playing else '全部播放')

    def group(self,key):
        self.app.layout=key
        for name,b in self.buttons.items():b.configure(bg=CYAN if name==key else BTN,fg=BG if name==key else INK)
        for t,src in zip(self.tiles,GROUPS[key]):t.set_source(src)

    def replay(self):
        for t in self.tiles:t.set_source(t.reader.source)
        if not self.playing:self.toggle()

    def tick(self):
        now=self.elapsed()
        for t in self.tiles:t.update(now)
        self.timer=self.frame.after(16 if self.playing or any(t.job for t in self.tiles) else 60,self.tick)

    def close(self):
        self.closed=True;self.frame.after_cancel(self.timer)
        for t in self.tiles:t.discard()
        self.pool.shutdown(wait=False,cancel_futures=True)
        self.frame.destroy()
