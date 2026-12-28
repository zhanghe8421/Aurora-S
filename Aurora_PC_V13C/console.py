"""Aurora S | PC workbench. No camera frame storage and no motion commands."""
import os, tkinter as tk
from PIL import Image,ImageTk
from stream import Session,Config,now,HERE
from fusion import geometry

BG='#0b1520';PANEL='#152535';TEXT='#eaf2fa';MUTED='#a5b9cc';GREEN='#51e0bf';GOLD='#ffca71';RED='#ff846e';BLUE='#76cfff'
COLORS={'CENTER':GREEN,'WEAK':GOLD,'STRONG':RED,'HOLD':MUTED}
WORDS={'CENTER':'中心稳定','WEAK':'弱跟随','STRONG':'强跟随','HOLD':'暂停'}
STATUS={'IDLE':'未选择','LOCK':'已锁定','SEARCH':'搜索中','CONFIRM':'确认中','RESELECT':'请重选'}
FONT='Microsoft YaHei UI'

class App:
    def __init__(self,root,tag='LIVE'):
        self.root=root;self.tag=tag;self.s=None;self.closing=False;self.restarting=False
        self.drag=self.shown=self.rect=self.stamp=None
        self.cfg=Config();self.ip='192.168.11.1'
        root.title('Aurora S  |  目标追踪与空间测量   V1.3-C')
        root.configure(bg=BG);root.geometry(f'{min(1250,root.winfo_screenwidth()-45)}x{min(790,root.winfo_screenheight()-90)}');root.minsize(940,590)
        root.protocol('WM_DELETE_WINDOW',self.close)
        root.bind('<Escape>',lambda e:self.clear())
        def bar(parent,bg=BG):
            f=tk.Frame(parent,bg=bg);f.pack(fill='x');return f
        def label(parent,text,color=TEXT,size=10,side='left',bold=False):
            t=tk.Label(parent,text=text,bg=parent['bg'],fg=color,font=(FONT,size,'bold' if bold else 'normal'),anchor='w')
            t.pack(side=side,padx=7,pady=5);return t
        def btn(parent,text,cmd):
            t=tk.Button(parent,text=text,command=cmd,font=(FONT,10),relief='flat',bd=0,padx=12,pady=6,bg='#253c51',fg=TEXT,activebackground=GREEN,activeforeground=BG,cursor='hand2')
            t.pack(side='left',padx=4,pady=4);return t
        host=tk.Frame(root,bg=BG);host.pack(fill='both',expand=True,padx=15,pady=9)
        head=bar(host);label(head,'AURORA  S',GREEN,15,bold=True);label(head,'目标追踪与空间测量    /    V1.3-C',TEXT,12)
        self.conn=label(head,'正在连接',MUTED,10,'right')
        ops=bar(host,PANEL)
        self.roi=btn(ops,'框选物体',lambda:self.set(mode='roi'));self.fish=btn(ops,'检测鱼类',lambda:self.set(mode='fish'))
        self.enh=btn(ops,'增强：关',lambda:self.set(udcp=not self.cfg.udcp))
        self.skip=btn(ops,'每 2 帧更新',lambda:self.set(interval={1:2,2:4,4:1}[self.cfg.interval]))
        self.cancel=btn(ops,'取消选择',self.clear);self.retry=btn(ops,'重新连接',self.reconnect)
        btn(ops,'打开记录',lambda:os.startfile(str(self.s.path)))
        self.hint=label(bar(host),'',MUTED)
        foot=bar(host);foot.pack(side='bottom')
        self.rate=label(foot,'',MUTED);self.info=label(foot,'',MUTED,9,'right')
        self.note=label(bar(host),'',GOLD);self.note.master.pack(side='bottom')
        body=tk.Frame(host,bg=BG);body.pack(fill='both',expand=True)
        panel=tk.Frame(body,bg=PANEL,width=246);panel.pack(side='right',fill='y',padx=(12,0));panel.pack_propagate(False)
        def item(txt,col=TEXT,size=11,bold=False):
            return label(bar(panel,PANEL),txt,col,size,bold=bold)
        self.zone=item('HOLD   暂停',MUTED,16,True);self.lock=item('未选择');self.targets=item('框选模式',MUTED,10)
        tk.Frame(panel,bg='#2a4258',height=1).pack(fill='x',padx=8,pady=4)
        self.valid=item('测距无效',GOLD);self.range=item('斜距    —',TEXT,15,True);self.z=item('光轴深度    —')
        self.az=item('水平角    —');self.el=item('俯仰角    —');self.point=item('右为正  /  上为正',MUTED,9)
        tk.Frame(panel,bg='#2a4258',height=1).pack(fill='x',padx=8,pady=4)
        self.bounds=[]
        for title,col,key in [('内框',GOLD,'inner'),('外框',RED,'outer')]:
            row=bar(panel,PANEL);label(row,title,col);btn(row,'−',lambda k=key:self.adjust(k,-2));self.bounds.append(label(row,'44%',TEXT));btn(row,'+',lambda k=key:self.adjust(k,2))
        self.c=tk.Canvas(body,bg='#03090e',highlightthickness=0,cursor='crosshair');self.c.pack(fill='both',expand=True)
        self.c.bind('<Button-1>',self.down);self.c.bind('<B1-Motion>',self.move);self.c.bind('<ButtonRelease-1>',self.up);self.c.bind('<Button-3>',lambda e:self.clear())
        self.c.bind('<Configure>',lambda e:self.resize());self.sync();self.start();self.tick()

    def resize(self):
        self.drag=self.stamp=None;self.c.delete('drag')

    def sync(self):
        for btn,on in [(self.roi,self.cfg.mode=='roi'),(self.fish,self.cfg.mode=='fish'),(self.enh,self.cfg.udcp)]:
            btn.config(bg=GREEN if on else '#253c51',fg=BG if on else TEXT)
        self.enh.config(text='UDCP：'+('开' if self.cfg.udcp else '关'))
        self.skip.config(text=f'每 {self.cfg.interval} 帧更新')
        self.hint.config(text='左键拖框，尽量选有纹理的物体表面。' if self.cfg.mode=='roi' else '左键点击单个鱼框的非重叠区域。')
        self.hint.config(text=self.hint['text']+'   右键或 Esc 取消。   黄框：弱跟随边界   /   红框：强跟随边界   /   青色十字：测距点')
        for lab,v in zip(self.bounds,[self.cfg.inner,self.cfg.outer]): lab.config(text=f'{v}%')

    def adjust(self,key,amount):
        self.set(**{key:getattr(self.cfg,key)+amount})

    def set(self,**kwargs):
        try: new=Config(**{**vars(self.cfg),**kwargs})
        except ValueError: self.root.bell();return
        if new==self.cfg:return
        self.cfg=new;self.resize();self.sync();self.s.change(new);self.shown=None;self.fields(None)

    def start(self):
        self.s=Session(self.ip,self.cfg,self.tag);self.restarting=False;self.shown=self.stamp=None

    def reconnect(self):
        self.restarting=True;self.s.shutdown();self.resize();self.fields(None)

    def close(self):
        self.closing=True;self.s.shutdown();self.root.withdraw()

    def clear(self):
        self.resize();self.shown=None;self.s.change(self.cfg,('clear',));self.fields(None)

    def down(self,e):
        if not self.shown or not self.rect or now()-self.shown[1]>.8:return
        a,t,ep=self.shown
        pt=geometry.to_pixel(e.x,e.y,self.rect,a.raw.shape)
        if not pt:return
        if self.cfg.mode=='fish':
            self.s.change(self.cfg,('select',a,(*pt,*pt),ep));self.shown=None;self.fields(None);return
        self.drag=(self.shown,pt,e.x,e.y,now());self.fields(None)

    def move(self,e):
        if not self.drag:return
        self.c.delete('drag');self.c.create_rectangle(*self.drag[2:4],e.x,e.y,outline=GREEN,width=3,tags='drag')

    def up(self,e):
        if not self.drag:return
        (a,t,ep),(x,y),_,_,_=self.drag;self.resize()
        left,top,w,h=self.rect
        u,v=geometry.to_pixel(max(left,min(left+w-1,e.x)),max(top,min(top+h-1,e.y)),self.rect,a.raw.shape)
        xy=(min(x,u),min(y,v),max(x,u)+1,max(y,v)+1)
        self.s.change(self.cfg,('select',a,xy,ep));self.shown=None

    def fields(self,a):
        zone=a.zone if a else 'HOLD';m=a.m if a else {};ok=m.get('valid',False)
        self.zone.config(text=zone+'   '+WORDS[zone],fg=COLORS[zone])
        who=('物体 01' if a.cfg.mode=='roi' else f'鱼 ID {a.tid}') if a and a.tid is not None else ''
        self.lock.config(text=(who+'   '+STATUS[a.state]).strip() if a else '等待画面')
        self.targets.config(text=('模板匹配' if a.cfg.mode=='roi' else f'鱼类轨迹 {len(a.rows)} 条')+('   /   UDCP V6' if a.cfg.udcp else '   /   原图') if a else '—')
        self.valid.config(text=('深度有效 · 精度未标定' if ok else m.get('reason','测距暂停')),fg=GREEN if ok else GOLD)
        self.range.config(text='斜距   '+(f"{m['range_m']:.3f} m" if ok else '—'))
        self.z.config(text='光轴深度   '+(f"{m['z_m']:.3f} m" if ok else '—'))
        self.az.config(text='水平角   '+(f"{m['az_deg']:+.1f}°" if ok else '—'))
        self.el.config(text='俯仰角   '+(f"{m['el_deg']:+.1f}°" if ok else '—'))
        self.point.config(text='右正 / 上正    '+(f"测点 {m['support']}/{m['samples']}" if m.get('samples') else ''))

    def draw(self,a):
        c=self.c;cw,ch=c.winfo_width(),c.winfo_height();h,w=a.raw.shape[:2]
        scale=min(cw/w,ch/h);W,H=max(1,round(w*scale)),max(1,round(h*scale));X,Y=(cw-W)//2,(ch-H)//2
        self.rect=(X,Y,W,H);c.delete('all');self.photo=ImageTk.PhotoImage(Image.fromarray(a.rgb).resize((W,H),Image.Resampling.BILINEAR))
        c.create_image(X,Y,image=self.photo,anchor='nw')
        def xy(x,y):return X+x*W/w,Y+y*H/h
        def box(b,color,n=2):return c.create_rectangle(*xy(*b[:2]),*xy(*b[2:4]),outline=color,width=n)
        for p,col in [(a.cfg.inner,GOLD),(a.cfg.outer,RED)]:
            dx=w*(1-p/100)/2;dy=h*(1-p/100)/2;box((dx,dy,w-dx,h-dy),col)
        for row in a.rows:
            if row[4]==a.tid and a.box:continue
            box(row,BLUE);u,v=xy(*row[:2]);v=max(Y+15,v);c.create_rectangle(u,v-15,u+55,v,fill=BG,width=0);c.create_text(u+2,v,text='ID '+str(row[4]),anchor='sw',fill=BLUE,font=('Consolas',10,'bold'))
        if a.box:
            box(a.box,BG,5);box(a.box,GREEN,3);u,v=xy(*a.box[:2]);v=max(Y+20,v)
            msg=('ROI' if a.cfg.mode=='roi' else f'ID {a.tid}')+'  '+a.zone+('  %.3f m'%a.m['range_m'] if a.m['valid'] else '  --')
            u=min(u,X+W-185);c.create_rectangle(u,v-20,u+185,v,fill=BG,width=0);c.create_text(u+4,v-1,text=msg,anchor='sw',fill=GREEN,font=('Consolas',10,'bold'))
            if a.m['valid']:
                u,v=xy(a.m['u']+.5,a.m['v']+.5)
                for col,n in [(BG,4),(GREEN,2)]:
                    c.create_line(u-8,v,u+8,v,fill=col,width=n);c.create_line(u,v-8,u,v+8,fill=col,width=n)
        self.fields(a)

    def tick(self):
        if self.closing:
            if not self.s.worker.is_alive(): self.root.destroy();return
            self.root.after(50,self.tick);return
        if self.restarting and not self.s.worker.is_alive(): self.start()
        s=self.s;frame,recv,fps=s.view();cw,ch=self.c.winfo_width(),self.c.winfo_height()
        if self.drag and (not frame or now()-self.drag[-1]>12 or frame[2]!=self.drag[0][2]): self.resize()
        self.conn.config(text=('已连接    '+self.ip if frame else '等待连接或新帧    '+self.ip),fg=GREEN if frame else GOLD)
        self.rate.config(text=f'同戳输入  {recv:.1f} FPS     /     处理输出  {fps:.1f} FPS     /     跳帧  {s.counts["skipped"]}')
        self.info.config(text='PC 端  ·  测点非物体质心  ·  不驱动云台')
        if self.drag: self.note.config(text='已冻结选框画面，松开鼠标后以原图建立模板。')
        elif frame:
            a,t,ep=frame
            if self.stamp!=a.ts:
                self.shown=frame;self.stamp=a.ts;self.draw(a)
            self.note.config(text=s.tip or ('目标丢失，请重新选择。' if a.state=='RESELECT' else f'{s.message}    ·    校正图 {a.raw.shape[1]} × {a.raw.shape[0]}    ·    {a.ms:.1f} ms / 帧    ·    仅保存数据日志'))
        else:
            self.shown=self.stamp=None;self.fields(None);self.c.delete('all')
            msg=s.error or ('正在重连 …' if self.restarting else s.message)
            if msg=='采集与处理正常':msg='没有新数据，已暂停输出'
            self.c.create_text(cw/2,ch/2,text=msg,fill=MUTED,font=(FONT,13),width=max(1,cw-60));self.note.config(text='画面未更新，距离和角度已清空。')
        self.root.after(30,self.tick)

if __name__=='__main__':
    root=tk.Tk();app=App(root);root.mainloop()

