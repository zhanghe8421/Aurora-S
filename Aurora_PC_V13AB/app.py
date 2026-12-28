"""Aurora S | V1.3-A/B. Offline preview never creates an SDK session."""
import argparse, csv, ipaddress, json, os, threading, time, traceback
from pathlib import Path
from datetime import datetime
from collections import deque
import tkinter as tk
from tkinter import messagebox
import numpy as np
from PIL import Image,ImageTk,ImageDraw
from geometry import measure, compare, validate, to_pixel
from device import capture, ROOT

BG='#0b1521'; CARD='#152637'; TEXT='#eff6fb'; SUB='#acbfd0'; GREEN='#4fe0bc'; GOLD='#ffc373'
clock=time.monotonic

def heat(z):
    ok=np.isfinite(z)&(z>0)
    idx=np.where(ok,np.minimum(z,5),0)*51
    colors=np.array([[252,90,50],[251,196,79],[68,211,177],[36,135,210],[60,57,146]])
    lut=np.array([np.interp(np.arange(256),np.linspace(0,255,len(c)),c) for c in colors.T],np.uint8).T
    rgb=lut[idx.astype(np.uint8)];rgb[~ok]=0
    return rgb


def demo(ip,stop,emit):
    cal=json.loads((ROOT/'demo_calibration.json').read_text('utf8'))['depth_calib']
    emit('device','离线演示   /   无设备连接');emit('calibration',cal)
    w,h=cal['width'],cal['height'];start=clock();i=0
    while not stop.is_set():
        x=110+int(32*np.sin(i/24));ts=1000000000+i*66666667
        z=np.full((h,w),3.,np.float32);z[70:157,x-40:x+40]=1.;z[62:167,257:348]=2.;z[:,:28]=np.inf
        a=Image.new('RGB',(w,h),'#254458');d=ImageDraw.Draw(a)
        for n in range(0,w,26): d.line((n,0,n,h),fill='#33596c')
        for n in range(0,h,26): d.line((0,n,w,n),fill='#33596c')
        d.rectangle((0,0,27,h),fill='#101923');d.rectangle((x-40,70,x+39,156),fill='#ffc373');d.rectangle((257,62,347,166),fill='#4fe0bc')
        for xx,yy,t in [(x-27,106,'Z = 1 m'),(275,106,'Z = 2 m'),(155,180,'Z = 3 m')]:d.text((xx,yy),t,fill=('#122031' if yy==106 else 'white'),font_size=14)
        d.text((39,10),'SIMULATION   /   NOT A CAMERA',fill='white',font_size=13)
        rgb=np.asarray(a);emit('preview',(ts,rgb,np.roll(rgb,-5,axis=1)))
        emit('depth',ts);emit('aligned',(ts,rgb,z,cal));i+=1
        stop.wait(max(.001,start+i/15-clock()))


class Feed:
    """Bounded latest-frame mailbox. UI owns the displayed snapshot."""
    def __init__(self):
        self.lock=threading.Lock();self.seen={};self.hist={};self.count={};self.stop=threading.Event()
    def emit(self,key,value):
        with self.lock:
            self.seen[key]=(clock(),value)
            if key in ('preview','depth','aligned'):
                self.hist.setdefault(key,deque(maxlen=31)).append(value if key=='depth' else value[0])
                self.count[key]=self.count.get(key,0)+1
    def read(self):
        with self.lock:
            hz={k:(len(v)-1)*1e9/(v[-1]-v[0]) for k,v in self.hist.items() if v[-1]>v[0]}
            return self.seen.copy(),self.count.copy(),hz
    def run(self,source,ip):
        try: source(ip,self.stop,self.emit)
        except Exception as ex:
            self.emit('error',str(ex));self.emit('diagnostics',traceback.format_exc())


def stamp():return datetime.now().astimezone().isoformat(timespec='milliseconds')
class App:
    def __init__(self,root,offline=False,base=None):
        self.win=root;self.offline=offline;self.base=base or ROOT/'runs';self.feed=None;self.worker=None
        self.batch=None;self.session=None;self.chosen=None;self.ruler=None;self.frozen=False;self.pic={};self.bounds={};self.updated=None;self.sequence=0
        if root.winfo_fpixels('1i')>105:root.tk.call('tk','scaling',1.4)
        root.title('Aurora S  |  双目观察与点测距   V1.3 A/B'+('   [离线模拟]' if offline else ''))
        root.geometry(f'{min(1430,root.winfo_screenwidth()-30)}x{min(900,root.winfo_screenheight()-84)}');root.minsize(970,620);root.configure(bg=BG)
        root.option_add('*Font',('Microsoft YaHei UI',10));root.protocol('WM_DELETE_WINDOW',self.quit)
        def label(parent,s,color=TEXT,size=10,bg=CARD,bold=False,**kw):
            return tk.Label(parent,text=s,fg=color,bg=bg,font=('Microsoft YaHei UI',size,'bold' if bold else 'normal'),anchor='w',justify='left',**kw)
        def btn(p,s,f,main=False):
            return tk.Button(p,text=s,command=f,relief='flat',bd=0,fg=BG if main else TEXT,bg=GREEN if main else '#264155',activebackground='#88edda',padx=12,pady=5,cursor='hand2')
        top=tk.Frame(root,bg=BG);top.pack(fill='x',padx=16,pady=(10,6))
        label(top,'AURORA   /   双目点测距',TEXT,15,BG,True).pack(side='left');label(top,'  V1.3  A/B',SUB,10,BG).pack(side='left')
        self.connect_btn=btn(top,'启动模拟' if offline else '连接设备',self.connect,True);self.connect_btn.pack(side='right')
        self.host=tk.Entry(top,bg=CARD,fg=TEXT,insertbackground=TEXT,disabledbackground=CARD,disabledforeground=SUB,width=16,bd=0,justify='center'); self.host.insert(0,'模拟信号' if offline else '192.168.11.1'); self.host.pack(side='right',padx=10,ipady=6)
        self.state=label(top,'就绪',GOLD,10,BG,wraplength=370);self.state.pack(side='right',padx=5)
        foot=tk.Frame(root,bg=BG);foot.pack(side='bottom',fill='x',padx=16,pady=(4,10))
        self.freeze_btn=btn(foot,'冻结画面',self.freeze);self.freeze_btn.pack(side='left')
        btn(foot,'清除选点',self.clear).pack(side='left',padx=8);btn(foot,'打开记录',self.folder).pack(side='right')
        self.stats=label(foot,'等待数据',SUB,10,BG);self.stats.pack(side='left',padx=5)
        side=tk.Frame(root,bg=CARD,width=284);side.pack(side='right',fill='y',padx=(0,14),pady=5);side.pack_propagate(False)
        def field(s,c=SUB,n=10,b=False,pad=3):
            l=label(side,s,c,n,CARD,b,wraplength=254);l.pack(fill='x',padx=14,pady=pad);return l
        self.name=field('未连接',GREEN,11,True,8)
        field('离线模拟 · 数值为人工设定' if offline else '接板测试 · 未作水下标定',GOLD,10,True)
        field('点击下排任一画面，固定像素连续测量。白十字为光心，黄圈为选点。')
        self.point=field('尚未选点',TEXT,11,True,6);self.distance=field('—  m',GREEN,23,True)
        self.xyz=field('空间斜距  R\n光轴深度  Z   —\n水平角   —    俯仰角   —\nX   —    Y   —',TEXT,10,False,2)
        self.quality=field('水平向右为正，俯仰向上为正。',SUB,10,False,5)
        field('对照光轴深度 Z（米，可留空）')
        self.reference=tk.Entry(side,bg=BG,fg=TEXT,insertbackground=TEXT,bd=0);self.reference.pack(fill='x',padx=14,ipady=5)
        tools=tk.Frame(side,bg=CARD);tools.pack(fill='x',padx=14,pady=7)
        btn(tools,'记录单点',self.save).pack(side='left')
        self.batch_btn=btn(tools,'采样 30 帧',self.start_batch,True);self.batch_btn.pack(side='right')
        self.note=field('只保存测量记录，不保存图像。');self.seq=field('',SUB,9)
        grid=tk.Frame(root,bg=BG);grid.pack(fill='both',expand=True,padx=(9,8))
        for i in range(2):grid.columnconfigure(i,weight=1,uniform='cols');grid.rowconfigure(i,weight=(11,9)[i],uniform='rows')
        self.can=[];self.titles=[];self.dirty=True
        for i,s in enumerate(['左目预览   /   仅观察','右目预览   /   仅观察','校正图   /   点击测距','光轴深度   /   橙近 · 蓝远 ≥5 m · 黑无效']):
            panel=tk.Frame(grid,bg=CARD);panel.grid(row=i//2,column=i%2,sticky='nsew',padx=5,pady=5)
            t=label(panel,s,GREEN if i>=2 else SUB,10,CARD,True);t.pack(fill='x',padx=10,pady=4);self.titles.append(t)
            c=tk.Canvas(panel,width=1,height=1,bg='#060e16',highlightthickness=0,cursor='crosshair' if i>=2 else 'arrow');c.pack(fill='both',expand=True)
            c.bind('<Configure>',lambda e:self.resize());c.bind('<Button-1>',lambda e,j=i:self.click(j,e));self.can.append(c)
        self.blank();root.after(35,self.tick)
    def resize(self): self.dirty=True
    def blank(self):
        self.packet=None;self.raw=None;self.bounds.clear();self.pic.clear();self.clear(); self.dirty=True
    def connect(self):
        if self.worker and self.worker.is_alive():
            self.feed.stop.set();self.state.config(text='正在断开…');self.connect_btn.config(state='disabled');self.blank();return
        ip=self.host.get().strip()
        if not self.offline:
            try:ip=str(ipaddress.IPv4Address(ip))
            except ValueError:self.state.config(text='请输入设备 IPv4 地址');return
        self.mode='SIM' if self.offline else 'LIVE';self.started=stamp();self.sequence=0
        self.session=self.base/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+self.mode);self.session.mkdir(parents=True)
        self.blank();self.feed=Feed();self.frozen=False;self.freeze_btn.config(text='冻结画面');self.connect_btn.config(text='断开');self.host.config(state='disabled');self.name.config(text='准备采集');self.note.config(text='只保存测量记录，不保存图像。')
        self.worker=threading.Thread(target=self.feed.run,args=(demo if self.offline else capture,ip),daemon=True);self.worker.start()
    def freeze(self):
        if self.batch is not None:return
        if not self.packet:return
        if not self.frozen and (not self.updated or clock()-self.updated>.8):return
        self.frozen=not self.frozen;self.freeze_btn.config(text='恢复实时' if self.frozen else '冻结画面');self.updated=None
        if self.frozen:self.state.config(text='已冻结 · 保存当前快照的测量值',fg=GOLD)
        if not self.frozen:self.packet=None;self.show_result();self.bounds.clear();self.dirty=True
    def clear(self):self.end_batch();self.chosen=None;self.ruler=None;self.dirty=True;self.show_result()
    def click(self,i,e):
        if self.batch is not None:return
        if i<2:self.note.config(text='原图不可直接测距，请点下排。');return
        if self.packet is None or i not in self.bounds:return
        uv=to_pixel(e.x,e.y,self.bounds[i],self.packet[2].shape)
        if uv is not None:
            self.chosen=uv;self.dirty=True;self.show_result();self.draw()
    def show_result(self):
        self.ruler=None
        if self.packet is not None and self.chosen is not None:
            _,_,z,cal=self.packet;self.ruler=measure(z,cal,self.chosen)
        m=self.ruler
        self.point.config(text='像素  %d, %d'%self.chosen if self.chosen else '尚未选点')
        if m and m['valid']:
            self.distance.config(text=f"{m['range_m']:.3f} m",fg=GREEN)
            self.xyz.config(text=f"空间斜距  R\n光轴深度  Z   {m['z_m']:.3f} m\n水平 {m['az_deg']:+.1f}°    俯仰 {m['el_deg']:+.1f}°\nX {m['x_m']:+.3f}    Y {m['y_m']:+.3f} m")
        else:
            self.distance.config(text='无效' if m else '—  m',fg=GOLD if m else SUB);self.xyz.config(text=(m['reason'] if m else '空间斜距  R')+'\n光轴深度  Z   —\n水平角   —    俯仰角   —\nX   —    Y   —')
        self.quality.config(text=(f"邻域有效 {m['coverage']:.0%}  ·  " if m else '')+'右、上为正角')
    def draw(self):
        arr=[None]*4
        if self.raw:arr[:2]=self.raw[1:]
        if self.packet:arr[2:]=[self.packet[1],heat(self.packet[2])]
        for i,(a,c) in enumerate(zip(arr,self.can)):
            c.delete('all');W,H=max(1,c.winfo_width()),max(1,c.winfo_height());self.bounds.pop(i,None)
            if a is None:
                self.pic.pop(i,None)
                c.create_text(W//2,H//2,text='等待双目预览' if i<2 else '等待同时间戳配对',fill=SUB,font=('Microsoft YaHei UI',11));continue
            h,w=a.shape[:2];r=min(W/w,H/h);ww,hh=max(1,int(w*r)),max(1,int(h*r));x,y=(W-ww)//2,(H-hh)//2
            self.bounds[i]=(x,y,ww,hh)
            self.pic[i]=ImageTk.PhotoImage(Image.fromarray(a).resize((ww,hh),Image.Resampling.NEAREST if i==3 else Image.Resampling.BILINEAR))
            c.create_image(x,y,image=self.pic[i],anchor='nw')
            if i>=2:
                _,_,cx,cy=validate(self.packet[3],(h,w));u=x+(cx+.5)*ww/w;v=y+(cy+.5)*hh/h
                for col,th in [('black',3),('white',1)]:
                    c.create_line(u-8,v,u+8,v,fill=col,width=th);c.create_line(u,v-8,u,v+8,fill=col,width=th)
                if self.chosen:
                    u=x+(self.chosen[0]+.5)*ww/w;v=y+(self.chosen[1]+.5)*hh/h
                    for col,th in [('black',4),('#ffdc50',2)]:c.create_oval(u-8,v-8,u+8,v+8,outline=col,width=th)
        self.dirty=False
    def start_batch(self):
        if self.batch is not None:self.end_batch();return
        if self.frozen or not self.packet or self.chosen is None:
            self.note.config(text='请恢复实时并在下排选点。');return
        try:compare(self.ruler,self.reference.get())
        except ValueError as ex:self.note.config(text=str(ex));return
        self.batch=[];self.batch_id=self.sequence+1;self.batch_btn.config(text='停止采样');self.reference.config(state='disabled');self.note.config(text='等待新帧，请保持目标静止。')
    def end_batch(self):
        if self.batch is None:return
        rows=self.batch;self.batch=None;self.batch_btn.config(text='采样 30 帧');self.reference.config(state='normal')
        good=[r for r in rows if r['valid']];note=f'有效 {len(good)}/{len(rows)}'
        if good:
            note+=f" · Z 中位 {np.median([r['z_m'] for r in good]):.3f} m"
            if 'error_z_m' in good[0]:note+=f" · 平均绝对误差 {100*np.mean([abs(r['error_z_m']) for r in good]):.2f} cm"
        self.note.config(text=note)
        if rows:
            with (self.session/'采样摘要.txt').open('a',encoding='utf-8-sig') as f:
                f.write(f"{self.mode}  组 {self.batch_id}  像素 {self.chosen}  对照 Z (m) {self.reference.get().strip() or '未填'}  {note}\n")
    def save(self,auto=False):
        if self.batch is not None and not auto:return
        if self.ruler is None or not self.packet:self.note.config(text='请先在下排有效画面上选点。');return
        if not self.frozen and (not self.updated or clock()-self.updated>.8):self.note.config(text='画面已过期，请等待新帧');return
        try:
            extra=compare(self.ruler,self.reference.get());row=dict(mode=self.mode,batch=self.batch_id if auto else None,recorded=stamp(),ts_ns=self.packet[0],frozen=self.frozen,**self.ruler,**extra)
            f=self.session/'points.csv';new=not f.exists()
            with f.open('a',encoding='utf-8-sig',newline='') as stream:
                w=csv.DictWriter(stream,fieldnames='mode batch recorded ts_ns frozen u v valid reason coverage spread_m x_m y_m z_m range_m az_deg el_deg reference_z_m error_z_m'.split());
                if new:w.writeheader()
                w.writerow(row)
            self.sequence+=1
            if auto:
                self.batch.append(row);self.note.config(text=f'已采样 {len(self.batch)} / 30 帧')
                if len(self.batch)>=30:self.end_batch()
                return
            self.note.config(text=f'已记 {self.sequence} 条'+(' · 无效点' if not self.ruler['valid'] else (f" · Z 误差 {extra['error_z_m']*100:+.1f} cm" if extra else ' · points.csv')))
        except (ValueError,OSError) as ex:
            if auto:self.end_batch()
            self.note.config(text=str(ex))
    def folder(self):self.base.mkdir(exist_ok=True,parents=True);os.startfile(str(self.session or self.base))
    def summary(self):
        seen,cnt,hz=self.feed.read();res=dict(mode=self.mode,started=self.started,finished=stamp(),address=self.host.get(),counts=cnt,recent_hz=hz,points=self.sequence)
        if 'preview' in seen:res['preview_shapes']=[v.shape for v in seen['preview'][1][1:]]
        if 'aligned' in seen:res['aligned_shape']=seen['aligned'][1][2].shape
        for k in ('calibration' ,'device','error','diagnostics'):
            if k in seen:res[k]=seen[k][1]
        (self.session/'session.json').write_text(json.dumps(res,indent=2,ensure_ascii=False),'utf8')
    def tick(self):
        if self.worker:
            alive=self.worker.is_alive();s,n,hz=self.feed.read();now=clock()
            if 'device' in s:self.name.config(text=s['device'][1])
            def fresh(k):return k in s and now-s[k][0]<=.8
            if not alive:
                self.end_batch();self.summary();self.state.config(text=s.get('error',(0,'已断开'))[1],fg=GOLD);self.blank();self.worker=None;self.frozen=False;self.host.config(state='normal');self.connect_btn.config(text='重新启动' if self.offline else '重新连接',state='normal');self.freeze_btn.config(text='冻结画面');self.seq.config(text='');self.name.config(text='已停止')
            elif not self.feed.stop.is_set():
                both=fresh('preview') and fresh('aligned')
                msg='模拟画面' if self.offline else '实时采集'
                if not both:msg='信号中断，等待新帧' if 'aligned' in s else s.get('status',(0,'正在连接…'))[1]
                if self.frozen:msg='画面冻结 · '+msg
                self.state.config(text=msg,fg=GREEN if both and not self.frozen else GOLD)
                if not self.frozen:
                    for attr,key in [('raw','preview'),('packet','aligned')]:
                        new=s[key][1] if fresh(key) else None
                        if getattr(self,attr) is not new:
                            setattr(self,attr,new);self.dirty=True
                            if key=='aligned':
                                self.updated=s[key][0] if new else None;self.show_result()
                                if self.batch is not None:
                                    if new is not None:self.save(True)
                                    else:self.end_batch()
                self.seq.config(text=('深度帧  '+str(self.packet[0])+' ns') if self.packet else '')
            self.stats.config(text=f"双目 {hz.get('preview',0):.1f} Hz    深度 {hz.get('depth',0):.1f} Hz    同戳配对 {n.get('aligned',0)} / {n.get('depth',0)}" if alive and fresh('depth') and fresh('preview') else '暂无实时频率')
        if self.dirty:self.draw()
        self.win.after(25,self.tick)
    def quit(self):
        self.end_batch()
        if self.worker:
            self.feed.stop.set();self.worker.join(1.5);self.summary()
        self.win.destroy()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--demo',action='store_true');parser.add_argument('--start',action='store_true');args=parser.parse_args()
    root=tk.Tk();app=App(root,args.demo)
    def fail(kind,exc,tb):
        traceback.print_exception(kind,exc,tb);messagebox.showerror('运行异常',str(exc));app.quit()
    root.report_callback_exception=fail
    if args.start:root.after(200,app.connect)
    root.mainloop()

