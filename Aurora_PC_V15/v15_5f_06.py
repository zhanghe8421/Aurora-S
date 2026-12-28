"""F06: operator-cued real occlusions. No command to a motor or change of tracker thresholds."""
import json, csv, time, os, shutil, math, sys, tkinter as tk, traceback
from pathlib import Path
from collections import deque
from datetime import datetime
import cv2 as cv
import numpy as np
from PIL import Image,ImageTk
from v15_5e_console import CompareSession, ROOT
from fusion import Config,geometry
from v15_5_probe import save_json

OUT=ROOT/'results/v15_5f/F06';OUT.mkdir(exist_ok=True,parents=True)
DUR=(.5,1.,2.,3.)

def first_run(mask,n=3):
    for i in range(len(mask)-n+1):
        if all(mask[i:i+n]):return i
    return None

def evaluate(rows,plan,folder):
    # Fixed target only. Cues are not ground truth; do not score a missed cue as success.
    t=np.array([r['t'] for r in rows]);v=np.array([r['texture'] for r in rows]);base=t<2.5
    ok=bool(base.sum()>=10 and np.mean(v[base]>=.85)>.9 and all(r['lock'] for r in rows if r['t']<2.5))
    start=first_run((t>=2.5)&(t<=plan['release']+1.2)&(v<.55),2)
    returned=first_run((np.arange(len(t))>start)&(v>=.90)) if start is not None else None
    result=dict(plan=plan,frames=len(rows),stable_baseline=ok,elapsed_s=float(t[-1]),max_gap_s=float(np.max(np.diff(t))) if len(t)>1 else None,
                no_output_frames=sum(r['D0_mm'] is None for r in rows),appearance_on_s=None if start is None else t[start],appearance_back_s=None if returned is None else t[returned],
                criterion='fixed ROI similarity <0.55 x2 then >=0.90 x3, lock IoU>=0.6 x3; no independent identity/occlusion ground truth',result='REVIEW')
    if not plan.get('abort') and ok and returned is not None and t[-1]-t[returned]>=3 and result['max_gap_s']<=.35:
        aligned=[r['lock'] and r['iou']>=.6 and r['texture']>=.90 for r in rows]
        found=first_run(aligned[returned:]);depth=first_run([a and r['candidate_mm'] is not None for a,r in zip(aligned,rows)][returned:]);loss=any(not r['lock'] for r in rows[start:returned+1]);
        result.update(observed_low_to_return_s=t[returned]-t[start],lost=loss,
            result=('RECOVERED' if loss else 'NO_LOSS') if found is not None else 'NOT_RECOVERED',
            lock_confirmation_s=t[returned+found+2]-t[returned] if found is not None else None,
            depth_confirmation_s=t[returned+depth+2]-t[returned] if depth is not None else None,
            candidates_during_low_texture=sum(r['candidate_mm'] is not None and r['texture']<.55 for r in rows[start:returned]),
            after_return_observation_s=t[-1]-t[returned])
    save_json(folder/'trial.json',result)
    with (folder/'events.csv').open('w',newline='',encoding='utf-8-sig') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return result

def locate(gray,z,ref):
    # No full-frame fallback to a different object. Match only near the original bench position.
    s=cv.matchTemplate(gray[34:97,178:264],ref,cv.TM_CCOEFF_NORMED)
    _,best,_,(i,j)=cv.minMaxLoc(s)
    s[max(0,j-9):j+10,max(0,i-10):i+11]=-1
    x,y=178+i,34+j
    depth=z[y+3:y+19,x+3:x+21]
    if best<.80 or best-s.max()<.05 or np.mean((depth>=.25)&(depth<=.60))<.70:return None
    return x,y,x+24,y+22


def reference():
    meta=json.loads((ROOT/'results/v15_5f/F02_20261223_163329/round3.json').read_text('utf8'))
    with np.load(ROOT/'runs'/meta['run']/'burst_001_043.npz') as a:im=a['rgb']
    return (cv.cvtColor(im,cv.COLOR_RGB2GRAY) if im.ndim==3 else im)[54:76,208:232].copy()


class TrialSession(CompareSession):
    def __init__(self,sim=None):
        self.recording=False;self.inbox={};self.packets=[];self.start_wall=None
        super().__init__('192.168.11.1',Config(), 'F06_TEST' if sim else 'F06_LIVE',source=sim)
    def emit(self,key,value):
        if key=='aligned':
            with self.cv:
                if self.recording:
                    ts,rgb,z,_=value;self.inbox[ts]=(time.monotonic(),rgb,z)
                    if len(self.inbox)>24:self.inbox.pop(next(iter(self.inbox)))
        super().emit(key,value)
    def start_trial(self,roi):
        with self.cv:
            if not self.last or self.last[0].state!='LOCK':raise ValueError('请先锁定')
            self.roi=roi;self.inbox.clear();self.packets.clear();self.start_wall=time.monotonic();self.recording=True
    def process(self):
        orig=self.observer.accept
        def accept(a,ep,rev):
            orig(a,ep,rev)
            if self.recording and a.ts in self.inbox:
                wall,rgb,z=self.inbox.pop(a.ts);point=a.comparison[-1]
                if len(self.packets)<360:
                    self.packets.append((a.ts,wall-self.start_wall,rgb,z,a.state,a.box,point,a.zone))
        self.observer.accept=accept
        super().process()
    def finish_trial(self,plan):
        with self.cv:
            self.recording=False;data=self.packets;self.packets=[];self.inbox.clear()
        if not data:return None
        folder=self.path/('occlusion_'+datetime.now().strftime('%H%M%S_%f'));folder.mkdir()
        save_json(folder/'plan.json',plan)
        ts,wall,rgb,z,*_=zip(*data);np.savez(folder/'raw.npz',ts_ns=ts,arrival_s=wall,rgb=rgb,z_m=z)
        x,y,r,b=self.roi;patches=[]
        for im in rgb:
            gray=im if im.ndim==2 else cv.cvtColor(im,cv.COLOR_RGB2GRAY);patches.append(gray[y:b,x:r])
        ref=np.median(np.array(patches[:min(12,len(patches))]),axis=0).astype('uint8');rows=[]
        for i,(ts,t,im,z,state,box,p,zone) in enumerate(data):
            overlap=0.
            if box:
                u,v,j,k=box;inter=max(0,min(j,r)-max(x,u))*max(0,min(k,b)-max(y,v));overlap=inter/((r-x)*(b-y)+(j-u)*(k-v)-inter)
            q=float(cv.matchTemplate(patches[i],ref,cv.TM_CCOEFF_NORMED)[0,0]);rows.append(dict(frame=i+1,ts_ns=ts,t=t,texture=q,lock=state=='LOCK',state=state,zone=zone,box=json.dumps(box),iou=overlap,D0_mm=p.values[0],D3_mm=p.values[1],D7_mm=p.values[2],D7_state=p.state,candidate_mm=p.values[2] if p.state=='OUTPUT' else None))
        return evaluate(rows,plan,folder)

class App:
    def __init__(self,root,sim=None):
        self.root=root;self.session=None;self.sim=sim;self.drag=None;self.current=None;self.roi=None;self.phase='idle';self.history=deque(maxlen=10);self.round=0;self.stamp=None;self.started=time.monotonic();self.rect=None
        root.title('Aurora S   /   F-06  静止纸盒遮挡恢复测试'+('  ·  模拟' if sim else ''));root.configure(bg='#0a1726');root.geometry('1010x700');root.minsize(810,570)
        def label(size,color):
            w=tk.Label(root,bg='#0a1726',fg=color,font=('Microsoft YaHei UI',-size,'bold'),pady=5);w.pack(fill='x');return w
        self.head=label(19,'#64ddcc');self.cue=label(30,'white');self.detail=label(16,'#bccfe4');self.status=label(15,'#ffcb78')
        bar=tk.Frame(root,bg='#0a1726');bar.pack(side='bottom',fill='x',pady=10)
        self.run=tk.Button(bar,text='开始本轮（空格）',command=self.go,bg='#51e0bf',font=('Microsoft YaHei UI',-16,'bold'),padx=14,pady=5);self.run.pack(side='left',padx=12)
        self.retry=tk.Button(bar,text='重做上轮',command=self.again);self.retry.pack(side='left',padx=5)
        tk.Button(bar,text='打开记录',command=lambda:os.startfile(str(self.session.path if self.session else OUT))).pack(side='right',padx=12)
        tk.Button(bar,text='退出',command=self.close).pack(side='right');self.canvas=tk.Canvas(root,bg='#060f19',highlightthickness=0);self.canvas.pack(fill='both',expand=True,padx=12)
        self.canvas.bind('<Button-1>',self.down);self.canvas.bind('<B1-Motion>',self.move);self.canvas.bind('<ButtonRelease-1>',self.up)
        root.bind('<space>',self.space);root.protocol('WM_DELETE_WINDOW',self.close);self.status.config(text='用纸板遮住纸盒上的文字，勿碰相机。红色遮挡，绿色移开。')
        self.ref=reference();self.last_auto=0;self.autobox=deque(maxlen=6)
        self.times=tk.StringVar(value='0.5 秒');self.menu=tk.OptionMenu(bar,self.times,*[f'{d:g} 秒' for d in DUR],command=self.choose_time);self.menu.pack(side='left',padx=6)
        self.find=tk.Button(bar,text='自动定位',command=self.auto);self.find.pack(side='left',padx=4)
        self.connect();self.tick()
    def auto(self):
        self.phase='select';self.roi=None;self.history.clear();self.autobox.clear();self.session.change(self.session.cfg,('clear',))
    def choose_time(self,value):
        self.round=DUR.index(float(value.split()[0]));self.auto()
        self.status.config(text='已切换测试时长。未判定的旧样本保留，不视为通过。')
    def connect(self):
        self.session=TrialSession(self.sim);self.started=time.monotonic();self.phase='select';self.roi=None;self.current=None;self.history.clear();self.stamp=None
    def space(self,e):self.go();return 'break'
    def go(self):
        if self.phase=='idle':
            if not self.session.worker.is_alive():self.round=min(3,self.round);self.autobox.clear();self.connect()
            return
        if self.phase!='ready' or len(self.history)<10 or not all(self.history) or not self.session.view()[0]:return
        if shutil.disk_usage(ROOT).free<1024**3:self.status.config(text='磁盘可用空间小于 1 GB');return
        self.session.start_trial(self.roi);self.phase='count';self.plan=dict(seconds=DUR[self.round],roi=self.roi,simulated=self.sim is not None);self.status.config(text='测试中，不要重新框选。')
    def again(self):
        if self.phase in ('ready','select','done') and self.round:
            self.round-=1;self.times.set(f'{DUR[self.round]:g} 秒');self.auto()
    def down(self,e):
        if self.phase not in ('ready','select') or not self.current or not self.rect:return
        q=geometry.to_pixel(e.x,e.y,self.rect,self.current[0].raw.shape)
        if q:self.drag=(self.current,q,e.x,e.y,time.monotonic())
    def move(self,e):
        if self.drag:
            self.canvas.delete('drag');self.canvas.create_rectangle(*self.drag[2:4],e.x,e.y,outline='#51e0bf',width=3,tags='drag')
    def up(self,e):
        if not self.drag:return
        (a,_,ep),(x,y),*_=self.drag;self.drag=None;self.canvas.delete('drag');pt=geometry.to_pixel(e.x,e.y,self.rect,a.raw.shape)
        if pt is None:return
        u,v=pt;self.roi=(min(x,u),min(y,v),max(x,u)+1,max(y,v)+1);self.select(a,ep)
    def select(self,a,ep):
        self.history.clear();self.phase='ready';self.session.change(self.session.cfg,('select',a,self.roi,ep))
    def draw(self,a):
        c=self.canvas;h,w=a.rgb.shape[:2];cw,ch=c.winfo_width(),c.winfo_height();k=min(cw/w,ch/h);W,H=max(1,round(k*w)),max(1,round(k*h));X,Y=(cw-W)//2,(ch-H)//2;self.rect=(X,Y,W,H);c.delete('all');self.photo=ImageTk.PhotoImage(Image.fromarray(a.rgb).resize((W,H)));c.create_image(X,Y,anchor='nw',image=self.photo)
        for box,col,dash in [(self.roi,'#ffcb78',(6,4)),(a.box,'#4ae4ae',())]:
            if box:
                x,y,r,b=box;c.create_rectangle(X+x*W/w,Y+y*H/h,X+r*W/w,Y+b*H/h,outline=col,width=3,dash=dash)
    def stop_trial(self,abort=None):
        if abort:self.plan.update(abort=abort,release=self.plan.get('release',0))
        self.phase='saving';self.cue.config(text='请移开遮挡物，正在保存',bg='#17514b');self.root.update_idletasks();res=self.session.finish_trial(self.plan)
        if not res or abort or res['result']=='REVIEW':self.status.config(text='本轮留待复核，不计成功。可重试，或在底部菜单切换时长。');self.auto();return
        word={'RECOVERED':'恢复候选','NOT_RECOVERED':'未自动恢复','NO_LOSS':'未失锁'}[res['result']]
        self.status.config(text=f"上轮：{word}，图像估计遮挡 {res['observed_low_to_return_s']:.2f} 秒。结果已存档。")
        self.round+=1;self.phase='done' if self.round==4 else 'select';self.times.set(f'{DUR[min(self.round,3)]:g} 秒');self.autobox.clear();self.roi=None;self.history.clear();self.session.change(self.session.cfg,('clear',))
    def tick(self):
        s=self.session;now=time.monotonic();self.current=s.view()[0];f=self.current;active=self.phase in ('count','red','green')
        if not active and self.phase!='idle' and (s.error or s.stop.is_set() or now-self.started>600):
            s.shutdown();self.phase='idle';self.status.config(text=s.error or '十分钟超时，已暂停连接')
        if self.drag and (not f or now-self.drag[-1]>8):self.drag=None;self.canvas.delete('drag')
        if f:
            a=f[0]
            if self.stamp!=a.ts and not self.drag:
                self.stamp=a.ts;self.draw(a);self.history.append(a.state=='LOCK' and a.m['valid'] and .25<=a.m['z_m']<=.6)
            if self.phase=='select' and not self.drag and self.last_auto!=a.ts and a.preview_depth is not None:
                self.last_auto=a.ts;box=locate(cv.cvtColor(a.raw,cv.COLOR_BGR2GRAY),a.preview_depth,self.ref);self.autobox.append(box)
                if box and len(self.autobox)==6 and all(q==box for q in self.autobox):
                    self.roi=box;self.select(a,f[2]);self.autobox.clear()
            z=a.comparison[-1].values[0];self.detail.config(text=f"{a.state}     Z：{z:.1f} mm     支持点 {a.m.get('support',0)}/9" if z else f"{a.state}   ·   {s.tip or a.m.get('reason') or '无目标距离'}")
        else:
            self.canvas.delete('all');self.history.clear();self.detail.config(text=s.error or '等待实时画面')
        if active:
            t=now-s.start_wall
            if not f:self.stop_trial('input stale')
            elif self.phase=='count' and t>=3:
                if not all(self.history):self.stop_trial('unstable baseline')
                else:self.plan['cover']=t;self.phase='red'
            elif self.phase=='red' and t-self.plan['cover']>=DUR[self.round]:self.plan['release']=t;self.phase='green'
            elif self.phase=='green' and t-self.plan['release']>=6:self.stop_trial()
        text='等待连接';color='#18344e';enabled=False
        if self.phase=='idle':text='连接已停止，按空格重连';enabled=not s.worker.is_alive()
        elif self.phase=='done':text='本轮结束，可切换时长或关闭窗口'
        elif self.phase=='select':text='自动定位中，也可手动框选纸盒中间文字'
        elif self.phase=='ready':
            enabled=len(self.history)==10 and all(self.history) and not self.drag
            text='按空格开始，倒计时 3 秒' if enabled else '等待连续锁定 · 请选 40 cm 处的文字区域'
        elif self.phase=='count':text=f'准备  {max(1,math.ceil(3-t))}   ·   先不要遮挡'
        elif self.phase=='red':text='现在遮挡！';color='#b32836'
        elif self.phase=='green':text='立即移开！保持不动，等待记录结束';color='#096655'
        self.head.config(text=f'F-06   /   第 {min(self.round+1,4)} 轮，共 4 轮   ·   计划遮挡 {DUR[min(self.round,3)]:g} 秒   ·   不控制设备')
        self.cue.config(text=text,bg=color);self.run.config(state='normal' if enabled else 'disabled',text='重新连接' if self.phase=='idle' else '开始本轮（空格）');self.retry.config(state='normal' if self.round and self.phase in ('select','ready','done') else 'disabled')
        for btn in (self.find,self.menu):btn.config(state='normal' if self.phase in ('select','ready','done') else 'disabled')
        self.timer=self.root.after(20,self.tick)
    def close(self):
        self.root.after_cancel(self.timer)
        if self.session.recording:self.stop_trial('operator closed')
        self.session.shutdown();self.root.withdraw();self.session.worker.join(8);self.root.destroy()

if __name__=='__main__':
    root=tk.Tk();app=App(root);root.mainloop()
