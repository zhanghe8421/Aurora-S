"""CAM-3576 PC interactive playback, Tk event loop + serialized inference worker."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import time, traceback, os, sys
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
from engine import Engine, TANK, FISH, RESULTS, HERE, Path, cv

BG='#0b141f'; PANEL='#132334'; INK='#eaf5ff'; MUTED='#9bb4c8'; CYAN='#4ae0ce'; AMBER='#ffb462'; BTN='#23394d'
FONT='Microsoft YaHei UI'
STATES={'READY':'等待框选','LOCK':'跟踪中','SEARCH':'搜索中','CONFIRM':'正在复核','RESELECT':'请重新选择','MULTI':'等待点选'}
ZONES={'CENTER':'中心稳定','WEAK':'弱跟随','STRONG':'强跟随','HOLD':'暂停跟随'}

def label(parent,text='',size=14,color=INK,bold=False,**kw):
    return tk.Label(parent,text=text,font=(FONT,-size,'bold' if bold else 'normal'),fg=color,bg=parent['bg'],anchor='w',**kw)

def button(parent,text,callback,primary=False):
    return tk.Button(parent,text=text,command=callback,bg=CYAN if primary else BTN,fg=BG if primary else INK,
                     activebackground='#64cbbb',activeforeground=BG,font=(FONT,-14,'bold'),bd=0,relief='flat',
                     padx=14,pady=7,highlightthickness=0,cursor='hand2',takefocus=False)

def strip(parent,bg=None):
    return tk.Frame(parent,bg=bg or parent['bg'],bd=0)

from pipeline import Options,source_type
from gallery import Gallery, TITLES, SEQUENCES

class Studio:
    def __init__(self,root,source=TANK,dest=RESULTS):
        self.root,self.s = root,Engine(dest)
        root.title('水下视觉工作台   /   CAM-3576   ·   PC 1.2')
        root.configure(bg=BG)
        root.geometry(f'{min(1400,root.winfo_screenwidth()-60)}x{min(840,root.winfo_screenheight()-85)}')
        root.minsize(980,620)
        self.worker = ThreadPoolExecutor(1,thread_name_prefix='vision')
        self.queue,self.stamps = deque(),deque(maxlen=25)
        self.job = self.drag = self.view = self.mapping = None
        self.closing = self.playing = self.ended = self.loading = False
        self.deadline = 0
        self.clock_active=False
        self.mode = 'roi'
        self.source = source
        self.enh = tk.BooleanVar(value=False)
        self.kind = tk.StringVar(value='V6')
        self.det = tk.BooleanVar(value=False)
        self.inner,self.outer = tk.IntVar(value=44),tk.IntVar(value=82)
        self.gallery=None
        self.layout='混合'
        self.dialog=None
        self.controls()
        root.protocol('WM_DELETE_WINDOW',self.quit)
        root.bind('<space>',lambda e:self.gallery.toggle() if self.gallery else self.play())
        root.bind('<Right>',lambda e:None if self.gallery else self.step())
        root.bind('<Escape>',lambda e:self.leave_gallery() if self.gallery else self.action('clear'))
        root.bind('<Control-o>',lambda e:None if self.gallery else self.open_file())
        self.load(source,'fish' if source in SEQUENCES else 'roi',source==TANK)
        self.timer=root.after(1,self.tick)

    def show_gallery(self):
        if self.gallery or self.closing:return
        if self.loading:
            self.say('请等当前素材加载完成后再打开多画面。',True)
            return
        self.pause()
        if self.s.rec or any(cmd=='record' for cmd,_ in self.queue) or (self.job and self.cmd=='record'):
            self.say('请先停止录制并保存，再进入多画面。',True)
            return
        self.drag=None
        self.canvas.delete('selection')
        self.gallery=Gallery(self,button,label,strip)

    def leave_gallery(self,source=None,mode=None):
        if not self.gallery:return
        self.gallery.close()
        self.gallery=None
        if source is not None:self.load(source,mode,source==TANK and mode=='roi')
        elif self.view:self.paint()

    def controls(self):
        bar=strip(self.root);bar.pack(fill='x',padx=18,pady=(12,10))
        label(bar,'水下视觉工作台',22,INK,True).pack(side='left')
        label(bar,'   /   CAM-3576    PC 1.2',13,CYAN,True).pack(side='left')
        for name,cb,primary in [('打开录像',self.open_file,False),('鱼群演示',lambda:self.load(FISH,'fish'),False),('水箱演示',lambda:self.load(TANK,'roi',True),False)]:
            button(bar,name,cb,primary).pack(side='right',padx=(8,0))
        self.perf_btn=button(bar,'实时 / 性能',self.performance)
        self.perf_btn.pack(side='right',padx=(8,0))
        self.gallery_btn=button(bar,'多画面',self.show_gallery,True)
        self.gallery_btn.pack(side='right',padx=(8,0))
        foot=strip(self.root);foot.pack(side='bottom',fill='x',padx=18,pady=10)
        button(foot,'打开结果目录',self.folder).pack(side='right')
        self.note=label(foot,'',14,MUTED);self.note.pack(side='left',fill='x',expand=True)
        main=strip(self.root);main.pack(fill='both',expand=True,padx=18)
        side=tk.Frame(main,width=282,bg=PANEL);side.pack(side='right',fill='y',padx=(14,0));side.pack_propagate(False)
        panel=strip(side);panel.pack(fill='both',expand=True,padx=15,pady=10)
        label(panel,'目标追踪',17,INK,True).pack(fill='x')
        modes=strip(panel);modes.pack(fill='x',pady=7)
        self.modes={}
        for key,title in [('roi','水箱框选'),('fish','鱼类点选')]:
            self.modes[key]=button(modes,title,lambda k=key:self.switch(k))
            self.modes[key].pack(side='left',fill='x',expand=True,padx=1)
        self.tip=label(panel,'',13,MUTED);self.tip.pack(fill='x')
        self.status=label(panel,'',20,CYAN,True);self.status.pack(fill='x',pady=(9,0))
        self.zone=label(panel,'',16,INK,True);self.zone.pack(fill='x',pady=(2,0))
        self.pos=label(panel,'',13,MUTED);self.pos.pack(fill='x',pady=(4,0))
        label(panel,'单目距离无效  ·  未连接云台',13,MUTED).pack(fill='x')
        self.clear_btn=button(panel,'解除选择    Esc',lambda:self.action('clear'));self.clear_btn.pack(fill='x',pady=8)
        tk.Frame(panel,height=1,bg=BTN).pack(fill='x',pady=4)
        self.check=tk.Checkbutton(panel,text='增强预览与保存',variable=self.enh,command=self.settings,
                                   bg=PANEL,fg=INK,activeforeground=CYAN,activebackground=PANEL,selectcolor=BTN,
                                   font=(FONT,-14),anchor='w',bd=0,highlightthickness=0,takefocus=False)
        line=strip(panel);line.pack(fill='x',pady=(0,2))
        self.check.pack(in_=line,side='left')
        self.algorithm=button(line,'UDCP V6',self.cycle)
        self.algorithm.configure(pady=2,padx=8)
        self.algorithm.pack(side='right')
        self.detcheck=tk.Checkbutton(panel,text='V6 输入检测器（重播）',variable=self.det,command=self.detector,
                                   bg=PANEL,fg=AMBER,activeforeground=CYAN,activebackground=PANEL,selectcolor=BTN,
                                   font=(FONT,-13),anchor='w',bd=0,highlightthickness=0,takefocus=False)
        self.detcheck.pack(fill='x',pady=(1,5))
        label(panel,'警戒框尺寸',16,INK,True).pack(fill='x')
        self.sliders=[]
        for var,start,end,caption,color in [(self.inner,15,64,'内框',CYAN),(self.outer,70,98,'外框',AMBER)]:
            row=strip(panel);row.pack(fill='x',pady=(5,1))
            label(row,caption,14,color,True).pack(side='left')
            val=label(row,f'{var.get()}%',14,color,True);val.pack(side='right')
            var.trace_add('write',lambda *_,v=var,l=val:l.configure(text=f'{v.get()}%'))
            sl=tk.Scale(panel,from_=start,to=end,variable=var,showvalue=False,orient='horizontal',bg=color,
                        troughcolor=BTN,highlightthickness=0,width=10,sliderlength=17,bd=0,activebackground=INK,
                        command=lambda _:self.settings(),takefocus=False)
            sl.pack(fill='x',pady=(2,7));self.sliders.append(sl)
        label(panel,'内框看中心，外框看目标边缘',13,MUTED).pack(fill='x',pady=(2,0))
        label(panel,'跟踪 ID 可能在交叉后发生误配',13,AMBER).pack(fill='x',pady=(3,0))
        left=strip(main);left.pack(fill='both',expand=True)
        meta=strip(left,PANEL);meta.pack(fill='x')
        self.rate=label(meta,'',13,CYAN,True);self.rate.pack(side='right',padx=12)
        self.info=label(meta,'',14,INK,True);self.info.pack(fill='x',padx=12,pady=8)
        actions=strip(left,PANEL);actions.pack(side='bottom',fill='x')
        self.play_btn=button(actions,'播放',self.play,True);self.play_btn.pack(side='left',padx=(8,4),pady=8)
        self.step_btn=button(actions,'下一帧',self.step);self.step_btn.pack(side='left',padx=4)
        self.restart=button(actions,'重播',self.replay);self.restart.pack(side='left',padx=4)
        self.rec_btn=button(actions,'开始录制',lambda:self.action('record'));self.rec_btn.pack(side='right',padx=8)
        self.snap_btn=button(actions,'截图',lambda:self.action('snap'));self.snap_btn.pack(side='right')
        self.elapsed=label(actions,'',13,MUTED);self.elapsed.pack(side='left',padx=10)
        self.progress=tk.Canvas(left,height=4,bg=BTN,highlightthickness=0);self.progress.pack(side='bottom',fill='x')
        self.canvas=tk.Canvas(left,bg='#050a10',highlightthickness=0,cursor='crosshair',width=1,height=1)
        self.canvas.pack(fill='both',expand=True)
        self.canvas.bind('<Configure>',lambda e:self.paint())
        self.canvas.bind('<Button-1>',self.press)
        self.canvas.bind('<B1-Motion>',self.move)
        self.canvas.bind('<ButtonRelease-1>',self.release)

    def say(self,text,warn=False): self.note.configure(text=text,fg=AMBER if warn else MUTED)
    def folder(self):
        self.s.dest.mkdir(exist_ok=True,parents=True)
        os.startfile(str(self.s.dest))

    def performance(self):
        if self.dialog and self.dialog.winfo_exists():self.dialog.lift();return
        if self.loading or self.closing:return
        self.leave_gallery()
        d=self.dialog=tk.Toplevel(self.root,bg=BG)
        d.title('实时输入与处理性能');d.transient(self.root);d.resizable(False,False)
        d.geometry(f'+{max(0,self.root.winfo_rootx()+70)}+{max(0,self.root.winfo_rooty()+58)}')
        d.bind('<Escape>',lambda _:d.destroy())
        panel=strip(d,PANEL);panel.pack(fill='x',padx=14,pady=(14,0))
        def line(parent):
            row=strip(parent);row.pack(fill='x',padx=16,pady=6);return row
        def choice(row,caption,var,value):
            tk.Radiobutton(row,text=caption,variable=var,value=value,bg=PANEL,fg=INK,activebackground=PANEL,
                           activeforeground=CYAN,selectcolor=BTN,font=(FONT,-14),bd=0).pack(side='left',padx=(0,9))
        label(line(panel),'实时输入',18,CYAN,True).pack(side='left')
        row=line(panel);self.live_mode=mode=tk.StringVar(d,value=self.mode)
        choice(row,'水箱拖框',mode,'roi');choice(row,'鱼群点选',mode,'fish')
        def entry(title,default='',secret=False):
            row=line(panel);label(row,title,width=7).pack(side='left')
            field=tk.Entry(row,width=31,font=(FONT,-14),bg=BG,fg=INK,insertbackground=INK,relief='flat',show='•' if secret else '')
            field.insert(0,default);field.pack(side='left',ipady=5,padx=(0,12));return row,field
        row,self.usb=entry('USB 编号','0');self.open_usb=button(row,'打开 USB',lambda:connect('USB'));self.open_usb.pack(side='right')
        row,self.url=entry('RTSP 地址',secret=True);self.open_rtsp=button(row,'打开 RTSP',lambda:connect('RTSP'));self.open_rtsp.pack(side='right')
        self.hint=label(line(panel),'粘贴完整 rtsp:// 地址。切源会结束当前录制。',13,MUTED);self.hint.pack(side='left')
        panel=strip(d,PANEL);panel.pack(fill='x',padx=14,pady=(10,0))
        label(line(panel),'UDCP V6 处理设置',18,CYAN,True).pack(side='left')
        opt=self.s.options
        self.par=tk.BooleanVar(d,value=opt.parallel);self.gpu=tk.BooleanVar(d,value=opt.gpu_rebuild)
        self.interval=tk.IntVar(d,value=opt.interval)
        row=line(panel)
        for text,var in [('增强与原图检测并行',self.par),('GPU 重建（需 CUDA）',self.gpu)]:
            tk.Checkbutton(row,text=text,variable=var,bg=PANEL,fg=INK,activebackground=PANEL,activeforeground=CYAN,
                           selectcolor=BTN,font=(FONT,-14),bd=0).pack(side='left',padx=(0,20))
        row=line(panel);label(row,'更新间隔（帧）  ').pack(side='left')
        for i in (1,2,3,4,6,8):choice(row,str(i),self.interval,i)
        label(line(panel),'建议逐帧更新。间隔越大，快速目标越容易出现残影。\n勾选「V6 输入检测器」时固定为串行、逐帧更新。',13,AMBER).pack(side='left')
        def apply():
            options=Options(parallel=self.par.get(),interval=self.interval.get(),gpu_rebuild=self.gpu.get())
            self.queue.append(('tune',(options,)));d.destroy()
        def connect(kind):
            src=(self.usb if kind=='USB' else self.url).get().strip()
            if source_type(src)!=kind or (kind=='USB' and len(src)>3) or (kind=='RTSP' and (not src[7:].strip('/') or any(c.isspace() for c in src))):
                self.hint.configure(text='请输入 0 至 999 的设备编号或完整的 rtsp:// 地址。',fg=AMBER);return
            selected=mode.get();apply();self.load(src,selected)
        row=line(d);self.apply_btn=button(row,'应用设置',apply,True);self.apply_btn.pack(side='right',pady=5)
        button(row,'取消',d.destroy).pack(side='right',padx=10)
        if self.s.live and self.view:
            self.disconnect=button(row,'断开并返回水箱',lambda:(d.destroy(),self.load(TANK,'roi',True)))
            self.disconnect.pack(side='left')
        d.grab_set();d.focus_set()

    def open_file(self):
        if self.loading:return
        self.pause()
        path=filedialog.askopenfilename(parent=self.root,title='打开本地录像',filetypes=[('视频','*.mp4 *.avi *.mov *.mkv *.m4v *.ts *.wmv'),('所有文件','*.*')])
        if path:self.load(path,self.mode)

    def switch(self,k):
        if self.mode!=k or self.view is None:self.load(self.source,k)

    def load(self,source,mode,preset=False):
        if self.loading or self.closing:return
        self.pause()
        self.view=self.drag=self.mapping=None
        self.loading=True
        self.ended=False
        self.source,self.mode,self.preset=source,mode,preset
        self.canvas.delete('all');self.progress.delete('all')
        for k,b in self.modes.items():b.configure(bg=CYAN if mode==k else BTN,fg=BG if mode==k else INK)
        self.tip.configure(text='拖框选择有纹理的区域' if mode=='roi' else '单击绿色框内的鱼，避开重叠处')
        self.info.configure(text='正在加载鱼类模型与首帧…' if mode=='fish' else '正在打开录像…')
        self.status.configure(text='加载中…');self.zone.configure(text='');self.pos.configure(text='')
        self.elapsed.configure(text='');self.rate.configure(text='')
        self.say('切换素材或模式将结束上一段录制，并从首帧开始。')
        if mode!='fish':self.det.set(False)
        self.detcheck.configure(state='disabled')
        self.queue.append(('load',(source,mode,preset,self.det.get())))

    def replay(self):self.load(self.source,self.mode,self.preset)
    def precise_timer(self,enabled):
        # Request short Windows timer ticks only during playback. Restore on pause and quit.
        if sys.platform!='win32' or enabled==self.clock_active:return
        import ctypes
        timer=ctypes.windll.winmm
        if enabled:self.clock_active=timer.timeBeginPeriod(1)==0
        else:
            timer.timeEndPeriod(1)
            self.clock_active=False

    def pause(self):
        self.precise_timer(False)
        self.playing=False;self.stamps.clear()
        self.play_btn.configure(text='播放')
        self.rate.configure(text='已结束' if self.ended else '已暂停')

    def play(self):
        if self.playing:self.pause()
        elif self.ended:self.replay()
        elif self.view and not self.drag:
            self.precise_timer(True)
            self.deadline=time.perf_counter();self.playing=True;self.play_btn.configure(text='暂停')

    def step(self):
        self.pause()
        if self.view and not self.ended and not self.drag and not self.queue and self.job is None:self.action('next_frame')

    def cycle(self):
        self.kind.set('BG+' if self.kind.get()=='V6' else 'V6')
        self.algorithm.configure(text='UDCP V6' if self.kind.get()=='V6' else '传统暗通道')
        self.enh.set(True)
        self.settings()

    def detector(self):
        if not self.loading and self.mode=='fish':self.replay()

    def settings(self):
        if self.queue and self.queue[-1][0]=='configure':self.queue.pop()
        if self.loading or self.view:self.queue.append(('configure',(self.enh.get(),self.inner.get(),self.outer.get(),self.kind.get())))

    def action(self,name,*args):
        if self.ended and name=='record' and not self.s.rec:
            self.say('当前录像已结束，请重播后开始录制。',True);return
        if self.view and not self.closing:self.queue.append((name,args))

    def point(self,x,y,clip=False):
        if not self.mapping:return None
        l,t,w,h,W,H=self.mapping
        if not clip and not(l<=x<l+w and t<=y<t+h):return None
        return max(0,min(W,round((x-l)*W/w))),max(0,min(H,round((y-t)*H/h)))

    def press(self,e):
        p=self.point(e.x,e.y)
        if p is None or self.drag:return
        self.pause()
        self.drag=(p,e.x,e.y,*self.view[:2],self.view[4])

    def move(self,e):
        if not self.drag or self.mode!='roi':return
        self.canvas.delete('selection')
        self.canvas.create_rectangle(*self.drag[1:3],e.x,e.y,outline='#ffea50',width=2,tags='selection')

    def release(self,e):
        if not self.drag:return
        (x,y),_,_,raw,rows,epoch=self.drag
        self.drag=None;self.canvas.delete('selection')
        r,b=self.point(e.x,e.y,True)
        box=(min(x,r),min(y,b),max(x,r),max(y,b)) if self.mode=='roi' else (x,y,x,y)
        self.action('select',box,raw,rows,epoch)

    def paint(self):
        if not self.view or self.drag:return
        im=self.view[2];H,W=im.shape[:2]
        cw,ch=self.canvas.winfo_width(),self.canvas.winfo_height()
        scale=min(cw/W,ch/H);w,h=max(1,round(scale*W)),max(1,round(scale*H))
        l,t=(cw-w)//2,(ch-h)//2
        self.mapping=(l,t,w,h,W,H)
        rgb=cv.cvtColor(cv.resize(im,(w,h)),cv.COLOR_BGR2RGB)
        self.photo=ImageTk.PhotoImage(Image.fromarray(rgb))
        self.canvas.delete('frame');self.canvas.create_image(l,t,anchor='nw',image=self.photo,tags='frame')
        self.progress.delete('all');self.progress.create_rectangle(0,0,cw*self.view[3],4,fill=CYAN,width=0)

    def refresh(self,cmd,result):
        s=self.s
        if cmd=='tune':
            self.say('性能设置已应用。增强显示由右侧开关控制。')
            if s.raw is None:return
        if cmd=='configure':
            self.say('预览和录制：'+s.display_mode+'   /   追踪输入：'+('UDCP V6' if s.detect_v6 else '原图'))
        if cmd=='load':
            self.loading=False
            self.restart.configure(text='重连' if s.live else '重播')
            self.detcheck.configure(state='normal' if self.mode=='fish' else 'disabled')
            self.say('演示已选中 A7。按空格播放，或拖框改选其他物体。' if self.preset else self.tip['text']+'。选中后按空格播放。')
            if s.live:self.say(self.tip['text']+'。中断超过 0.5 秒后需重新选择。')
        if cmd=='next_frame' and s.live and self.view and self.view[4]!=s.interruptions:
            self.say('实时画面发生中断，已重置跟踪，请重新选择目标。',True)
        if cmd=='next_frame' and not result:
            self.pause();self.ended=True;self.say('播放结束。按重播回到首帧，录制结果已自动收尾。')
        if cmd=='select':self.say('已选择目标。按空格继续播放。' if s.state=='LOCK' else '未能确认目标，请重新选择。',s.state!='LOCK')
        if cmd=='select' and s.live and s.state=='LOCK':self.say('已选择，正在实时跟随。')
        if cmd=='clear':self.say(self.tip['text'])
        if cmd=='record' and s.rec:self.say('录制中，包含当前帧及后续新帧。暂停期间不重复写入。')
        if cmd in ('record','snap') and s.last_saved and (cmd=='snap' or not s.rec):self.say('已保存到结果目录  /  '+s.last_saved.name)
        self.rec_btn.configure(text='停止录制' if s.rec else '开始录制',bg='#a43842' if s.rec else BTN)
        title=source_type(s.source) if s.live else TITLES.get(s.source,Path(s.source).name[:29])
        self.info.configure(text=f'{title}     {s.w} × {s.h}   /   {s.fps:g} FPS')
        target=('ROI' if s.mode=='roi' else f'#{s.selected}') if s.selected else ''
        self.status.configure(text=f'{STATES[s.state]}   {target}',fg=CYAN if s.state=='LOCK' else AMBER)
        self.zone.configure(text=f'{ZONES[s.zone]}    ·    {len(s.rows)} 个目标',fg=AMBER if s.zone=='STRONG' else INK)
        self.pos.configure(text='目标中心   '+('%.0f, %.0f px'%s.center if s.center else '—'))
        detail=f'跳过 {s.drops}  ·  连接 {s.generation}' if s.live else f'{s.n} / {s.total or "?"}'
        self.elapsed.configure(text=f'{s.seconds:05.2f} s    {detail}')
        self.view=(s.raw,s.rows,s.preview,s.n/s.total if s.total else 0,s.interruptions)
        if s.live and cmd in ('load','select') and not self.playing:self.play()
        if cmd=='next_frame' and result and self.playing:
            self.stamps.append(time.perf_counter())
            if len(self.stamps)>1:self.rate.configure(text=f'{s.timings["total_ms"]:.0f} ms    显示   {(len(self.stamps)-1)/(self.stamps[-1]-self.stamps[0]):.1f} FPS')
        elif not self.playing:self.rate.configure(text='已结束' if self.ended else '已暂停')

    def tick(self):
        repaint=False
        if self.job and self.job.done():
            cmd=self.cmd
            try:
                result=self.job.result()
                if not self.closing and (not self.loading or cmd=='load'):
                    self.refresh(cmd,result);repaint=True
            except Exception as exc:
                self.pause();self.say(str(exc)[:95],True)
                with (HERE/'studio.log').open('a',encoding='utf-8') as f:traceback.print_exc(file=f)
                if cmd in ('load','next_frame','record','configure','tune'):
                    self.s.close();self.loading=False;self.view=self.mapping=self.drag=None;self.queue.clear()
                    self.det.set(False);self.enh.set(False);self.s.enh=False
                    self.detcheck.configure(state='disabled')
                    self.canvas.delete('all');self.status.configure(text='请重新打开')
                    self.info.configure(text='处理失败，详情见 studio.log');self.rec_btn.configure(text='开始录制',bg=BTN)
                    self.zone.configure(text='');self.pos.configure(text='')
                elif self.view:self.paint()
            self.job=None
        if self.job is None:
            if self.closing:
                self.worker.shutdown(wait=True)
                try:self.s.close()
                finally:self.root.destroy()
                return
            now=time.perf_counter()
            if not self.queue and self.playing and (self.s.live or now>=self.deadline):
                self.queue.append(('next_frame',()))
                self.deadline=max(now+0.5/self.s.fps,self.deadline+1/self.s.fps)
            if self.queue:
                self.cmd,args=self.queue.popleft()
                self.job=self.worker.submit(getattr(self.s,self.cmd),*args)
        # Render the immutable snapshot while the worker processes the next frame.
        if repaint:self.paint()
        self.timer=self.root.after(1 if self.job or self.playing or self.queue else 15,self.tick)

    def quit(self):
        if self.gallery:self.leave_gallery()
        self.closing=True;self.pause();self.say('正在完成保存并关闭…')

if __name__=='__main__':
    win=tk.Tk()
    app=Studio(win,sys.argv[1] if len(sys.argv)>1 else TANK)
    def welcome():
        if app.closing:return
        if app.loading:win.after(25,welcome)
        else:app.show_gallery()
    if len(sys.argv)==1:win.after(25,welcome)
    win.mainloop()

