"""V15.15 F-series observation workbench. Simulation by default; no actuation."""
import argparse,os,time,math,tkinter as tk
from tkinter import ttk,messagebox
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import cv2 as cv
import numpy as np
from PIL import Image,ImageTk
from v15_9_console import Workbench as Parent,label,button,fmt,BG,PANEL,FG,GOLD,DIM,FONT
from v15_15.bench import Bench,Demo,foreground_mask
from v15_15.protocol import BUILD,CASES,TAGS,NEW,observe_s,duration,save
from v15_15.videos import COLORS,STATES,SessionVideos

GREEN=COLORS[NEW]
from v15_15.protocol import FIXED,NEGATIVE
GUIDE={
 'F01':'40 cm，框选有文字的正面 · 全程不动，不遮挡',
 'F02':'30 cm 起步，沿光轴移至 40 cm 再返回',
 'F03':'约 40 cm，往返横移，保持可见',
 'F04':'约 40 cm，往返竖移，保持可见',
 'F05':'约 30 cm，框比物体大一圈，前后往返',
 'F06':'约 30 cm，框偏左或偏右，中心仍在物体上',
 'F07':'约 40 cm，缓慢转动物体，正面纹理可见',
 'F08':'约 40 cm，准备遮挡板，原物 A 不移动',
 'F09':'40 cm，备相似物 B · 仅替换实验延长搜索至 15 秒',
 'F10':'换另一种有纹理的物体，重新框选',
 'F11':'将目标缓慢移到红线再回中，不出画',
 'F12':'目标静止，缓慢平移相机，避免拉扯线缆'}
class Workbench(Parent):
    def __init__(self,root,*,live=False,source=None):
        cv.setNumThreads(1)
        self.root=root;self.live=live;self.source=source if source is not None else (None if live else Demo())
        self.mode='实物采集' if live else '模拟演练 · 不连接设备'
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='F-video');self.jobs=[];self.history=deque(maxlen=120)
        root.title('Aurora S  |  '+BUILD+'  |  '+self.mode+'  |  同帧对照与同步录像')
        root.configure(bg=BG);root.geometry('1220x790');root.minsize(980,650)
        top=tk.Frame(root,bg=BG);top.pack(fill='x',padx=14,pady=(8,3))
        label(top,BUILD+'  /  '+self.mode,18,GREEN if live else GOLD).pack(side='left')
        self.play=button(top,'录像列表',self.playback);self.play.pack(side='right')
        button(top,'记录目录',self.folder).pack(side='right',padx=5)
        self.reset=button(top,'清除选框',self.clear);self.reset.pack(side='right')
        self.find=button(top,'手动框选' if live else '选中模拟物',self.locate);self.find.pack(side='right',padx=5)
        label(top,'仅观察 · 无控制输出',13,DIM).pack(side='right',padx=6)
        bar=tk.Frame(root,bg=BG);bar.pack(fill='x',padx=14,pady=3)
        self.kind=ttk.Combobox(bar,state='readonly',width=29,font=(FONT,-15),values=[k+'   '+v[0] for k,v in CASES.items()]);self.kind.current(0);self.kind.pack(side='left')
        self.duration=ttk.Combobox(bar,state='readonly',width=7,font=(FONT,-15),values=['1 秒','2 秒','3 秒','4 秒','5 秒']);self.duration.current(2);self.duration.pack(side='left',padx=7)
        self.kind.bind('<<ComboboxSelected>>',self.change_case)
        self.layers={}
        for name in ('前景','核心','双框'):
            v=tk.BooleanVar(value=True);self.layers[name]=v
            tk.Checkbutton(bar,text=name,font=(FONT,-14),variable=v,bg=BG,fg=FG,activebackground=BG,activeforeground=FG,selectcolor=PANEL,command=self.redraw).pack(side='left')
        self.rate=label(bar,'输入就绪检查',13,DIM);self.rate.pack(side='right')
        self.cue=label(root,'等待画面',19,bg=PANEL);self.cue.pack(fill='x',padx=14,pady=5,ipady=6)
        foot=tk.Frame(root,bg=BG);foot.pack(side='bottom',fill='x',padx=14,pady=9)
        self.start=button(foot,'开始记录（空格）',self.go,GREEN);self.start.pack(side='left')
        self.mark=button(foot,'实际场景',lambda:self.s.operator_action('mark'),COLORS[TAGS[0]]);self.mark.pack(side='left',padx=7)
        self.confirm=button(foot,'确认并观察',lambda:self.s.operator_action('confirm'),GOLD);self.confirm.pack(side='left')
        self.abort=button(foot,'中止本轮',self.cancel);self.abort.pack(side='right');self.undo=button(foot,'撤销标记',lambda:self.s.operator_action('undo'));self.undo.pack(side='right',padx=7)
        self.note=label(root,'',14,GOLD);self.note.pack(side='bottom',fill='x',padx=10,pady=3)
        self.diag=label(root,'',14,GREEN,bg=PANEL);self.diag.pack(side='bottom',fill='x',padx=14,pady=3,ipady=5)
        body=tk.Frame(root,bg=BG);body.pack(fill='both',expand=True,padx=14)
        right=tk.Frame(body,bg=BG,width=320);right.pack(side='right',fill='y',padx=(8,0));right.pack_propagate(False)
        self.cards={}
        for k in TAGS:
            card=tk.Frame(right,bg=PANEL);card.pack(fill='both',expand=True,pady=2)
            title=label(card,k,16,COLORS[k],PANEL,anchor='w');title.pack(fill='x',padx=9,pady=(4,0))
            detail=label(card,'等待框选',13,FG,PANEL,anchor='w',justify='left');detail.pack(fill='x',padx=9)
            self.cards[k]=(title,detail)
        self.assist=label(right,'V15.14 · 等待选择',14,GOLD,PANEL,justify='left',anchor='w')
        self.assist.pack(fill='x',pady=3,ipady=6)
        self.position=label(right,'V15.14 · 相机坐标 / cm',13,DIM,PANEL);self.position.pack(fill='x',pady=(4,0))
        self.graph=tk.Canvas(right,height=93,bg=PANEL,highlightthickness=0);self.graph.pack(fill='x')
        left=tk.Frame(body,bg=BG);left.pack(side='left',fill='both',expand=True)
        label(left,'橙虚线 手选   ·   绿虚线 修正   ·   紫虚线 初始备用区   ·   青色 前景   ·   蓝色 核心',13,DIM).pack(side='bottom',pady=4)
        self.c=tk.Canvas(left,bg='#050b11',highlightthickness=0,cursor='crosshair');self.c.pack(fill='both',expand=True)
        self.c.bind('<Button-1>',self.down);self.c.bind('<B1-Motion>',self.move);self.c.bind('<ButtonRelease-1>',self.up)
        self.c.bind('<Configure>',self.redraw);root.bind('<space>',self.space);root.protocol('WM_DELETE_WINDOW',self.close)
        self.connect();self.change_case();self.tick()

    def redraw(self,event=None):self.stamp=None

    def connect(self):
        self.last=self.frame=self.rect=self.stamp=self.drag=None;self.demo_stage=None;self.history.clear()
        self.s=Bench(live=self.live,source=self.source);self.videos=SessionVideos(self.s.path)
        if isinstance(self.source,Demo):self.source.prepare(self.case)
        self.note.config(text='自检通过 · 每轮结束自动生成原画与两版对照 MP4')

    def change_case(self,event=None):
        if self.s.active:return
        self.clear();self.duration.set(str(duration(self.case,3))+' 秒')
        self.duration.config(state='disabled' if self.case in FIXED else 'readonly')
        if isinstance(self.source,Demo):self.source.prepare(self.case)
        self.note.config(text='实物拖框；模拟点「选中模拟物」。仅 F08、F09 遮挡，其余按提示操作。')

    def clear(self):
        if self.s.active:return
        super().clear();self.history.clear();self.note.config(text='请重新选择目标，选框中心应位于有纹理的目标正面。')

    def locate(self):
        if not self.frame or self.s.active:return
        if self.live:self.note.config(text='请在左侧画面用鼠标左键拖出目标框；松开后核对青色前景。')
        else:self.select(self.frame,Demo.roi(self.case))

    def select(self,f,roi):
        self.history.clear();self.last=None;self.stamp=None
        try:self.s.select_box(f,roi,self.case in NEGATIVE)
        except (ValueError,RuntimeError,cv.error) as exc:
            self.note.config(text='请重新框选有纹理、有深度的区域（至少 18 × 18） · '+str(exc)[:54]);return
        errors=self.s.trio.errors
        self.note.config(text=('旧版未初始化：'+'、'.join(errors)+'。将保留为待复核记录。') if errors else '两版同帧 · 检查修正框和前景。自动标记仅作辅助，不会替代实际确认。')

    def go(self):
        if self.jobs:return
        if self.s.stop.is_set() and not self.s.worker.is_alive():self.connect();return
        if self.last or self.drag or self.s.active:return
        try:
            seconds=float(self.duration.get().split()[0])
            if self.case in FIXED and seconds!=FIXED[self.case]:raise ValueError('时长显示不一致，请重新选择实验')
            self.s.begin(self.case,seconds)
            for w in (self.kind,self.duration,self.reset,self.find,self.start):w.config(state='disabled')
        except (ValueError,KeyError,TypeError,IndexError,OSError,RuntimeError,cv.error) as exc:
            self.note.config(text='禁止录制：'+str(exc)[:86])

    def playback(self):os.startfile(str(self.s.path/'videos.html'))

    def done(self,a):
        self.last=a;self.demo_stage=None;self.history.clear();self.stamp=None
        if isinstance(self.source,Demo):self.source.prepare(self.case)
        self.jobs.append(self.pool.submit(self.videos.scan))
        summary='   '.join(f"{k} {v['action_lock']}/{v['action_n']}" for k,v in a.meta.get('audit',{}).items())
        self.note.config(text=('操作窗锁定：'+summary if summary else a.reason)+' · 录像后台导出')

    def plot(self,a):
        if not a or not a.dual:self.assist.config(text='V15.14 · 等待选择')
        chart=self.graph;chart.delete('all');row=a.dual if a else {}
        xyz=tuple(row.get(NEW+'_'+k+'_m') for k in 'xyz')
        if row and (not self.history or a.ts!=self.history[-1][0]):self.history.append((a.ts,xyz))
        self.position.config(text='V15.14 · 相机坐标 / cm   '+(f"斜距 {row[NEW+'_range_m']*100:.1f}" if xyz[2] is not None else '无空间输出'))
        for j,(axis,col) in enumerate(zip('XYZ',('#ffc970','#a8bfff',GREEN))):
            y=15+j*30;value=xyz[j];chart.create_text(8,y,anchor='w',text=axis+'  '+('—' if value is None else f'{value*100:+.1f}'),fill=col,font=(FONT,-13,'bold'))
            chart.create_line(83,y,312,y,fill='#31465b');last=None
            if not self.history:continue
            for t,p in self.history:
                x=310-(self.history[-1][0]-t)*1e-9*28
                if x<83 or p[j] is None:last=None;continue
                v=y-12*max(-1,min(1,(p[j]-(.4 if j==2 else 0))/.2))
                if last and x-last[0]<9:chart.create_line(*last,x,v,fill=col,width=2)
                last=(x,v)

    def draw(self,a):
        self.c.delete('all');h,w=a.raw.shape[:2];W,H=self.c.winfo_width(),self.c.winfo_height();scale=min(W/w,H/h)
        iw,ih=max(1,round(w*scale)),max(1,round(h*scale));x=(W-iw)//2;y=(H-ih)//2;self.rect=x,y,iw,ih
        rgb=cv.cvtColor(a.raw,cv.COLOR_BGR2RGB);row=a.dual
        if row and self.layers['前景'].get():
            e=a.outcomes[NEW];mask=foreground_mask(a.preview_depth,e.box,e.depth_m)
            if mask is not None:rgb[mask]=rgb[mask]*.60+np.array([24,220,180])*.4
        self.photo=ImageTk.PhotoImage(Image.fromarray(rgb).resize((iw,ih)));self.c.create_image(x,y,anchor='nw',image=self.photo)
        def rect(box,color,offset=0,width=2,dash=None):
            l,t,r,b=box;self.c.create_rectangle(x+l*iw/w-offset,y+t*ih/h-offset,x+r*iw/w+offset,y+b*ih/h+offset,outline=color,width=width,dash=dash)
        if self.layers['双框'].get():
            for q,col in ((.44,'#ffc458'),(.82,'#ff675c')):rect(((1-q)*w/2,(1-q)*h/2,(1+q)*w/2,(1+q)*h/2),col,width=1)
        if row:
            rect(row['manual_roi'],GOLD,9,dash=(6,4));rect(row['corrected_roi'],GREEN,6,dash=(3,3))
            if self.layers['核心'].get():
                if a.witness_roi:rect(a.witness_roi,'#e292ff',width=2,dash=(4,3))
                for q in a.cores:rect(q,'#58caff',width=1)
        for j,k in enumerate(TAGS):
            title,detail=self.cards[k];e=a.outcomes.get(k)
            if not e:title.config(text=k);detail.config(text='等待选框');continue
            if e.box:rect(e.box,COLORS[k],2*(1-j))
            status={'SPACE':'空间锁定','IMAGE':'仅图像','UNAVAILABLE':'初始化失败'}.get(row[k+'_level'],STATES[e.state])
            title.config(text=f"{k}   {status}   /   {row[k+'_zone']}")
            val='—' if e.depth_m is None else f'{e.depth_m*100:.1f}'
            detail.config(text=f"光轴 {val} cm    候选 {fmt(row[k+'_candidate_mm'],0)} mm\n外观 {e.votes}    深度 {e.depth_votes}    再失锁 {row[k+'_re_losses']} 次\n{e.reason}   ·   {row[k+'_ms']:.1f} ms")
        self.plot(a)
        if row:
            get=lambda k:row[NEW+'_'+k]
            state=('备用前景接续' if get('witness') else '主模板' if get('state')=='LOCK' else '未锁定')
            conflict=get('refusal')=='rival' or get('competition')=='ambiguous' or get('reason')=='ambiguous'
            if conflict:state='候选竞争 · 暂停复核'
            elif get('refusal'):state='备用未通过 · '+get('refusal')
            available='已建' if a.witness_roi else '未建'
            warning=' · 长时接续' if get('assist_ms')>=2000 else ''
            self.assist.config(text=f"  {state}{warning}   /  备用区{available}\n  连续 {get('assist_run')} 帧 · 跨度 {get('assist_ms')/1000:.2f} s\n  中心深度支持 {get('depth_support'):.0%}  ·  D7 {get('d7')}",fg=GOLD if conflict or get('witness') or get('refusal') else GREEN)
            act={'keep':'保留原框','normalize':'前景修正','repair':'小框修复'}[row['action']]
            self.diag.config(text=f"{act}    质量 {row['quality']} 分    前景 {row['coverage']:.0%} → {row['fill']:.0%}    核心 {row['cores']}    区域变化 / 稳定帧 {row['auto_lost'] or '—'} / {row['auto_visible'] or '—'}")
        else:self.diag.config(text='同色实线对应两版追踪结果 · 内框 44% / 外框 82% · 图像锁定不等于空间锁定')

    def tick(self):
        s=self.s;finished=s.advance()
        if finished:self.done(finished)
        a=s.active;stage=a.stage if a else 'IDLE';clock=time.monotonic();f,hz,out=s.view()
        if isinstance(self.source,Demo) and a and stage!=self.demo_stage:
            self.demo_stage=stage
            if stage=='ACTION':self.source.act(a.case)
            if stage=='WAIT':self.source.reveal(a.case)
        if f and isinstance(self.source,Demo) and not a and not s.trio:
            # Do not use the previous scene's last displayed frame for a new selection.
            expected,_=self.source.pair()
            if not np.array_equal(expected,f[0].raw[:,:,0]):f=None
        if f and not self.drag:
            self.frame=f
            if self.stamp!=f[0].ts:self.draw(f[0]);self.stamp=f[0].ts
        elif not f and not self.drag:
            self.frame=self.stamp=None;self.c.delete('all');self.plot(None)
            for k,(title,info) in self.cards.items():title.config(text=k);info.config(text='等待新帧')
            self.diag.config(text=s.error or '等待同步图像和深度')
        while self.jobs and self.jobs[0].done():
            job=self.jobs.pop(0);failure=job.exception()
            if failure:self.note.config(text='录像导出失败：'+str(failure)[:62])
            elif not a and self.last:self.note.config(text=self.videos.status+' · 点「录像列表」查看本次会话')
        check=s.trio.check[0] if s.trio else 'WAIT';ready=bool(s.ready>=10 and check=='READY' and f and not a and not self.drag and not self.last)
        self.rate.config(text=f"输入 {hz:.1f} / 处理 {out:.1f} fps    跳过 {s.counts['skipped']}    就绪 {s.ready}/10")
        color=PANEL
        if stage=='BASELINE':text=f'准备 {max(1,math.ceil(3-clock+a.start))} 秒 · 保持不动'
        elif stage=='ACTION':text=CASES[a.case][1]+f' · {max(1,math.ceil(a.seconds-clock+a.at))} 秒';color='#933741'
        elif stage=='WAIT':text=CASES[a.case][2]+'，完成后点蓝色标记';color='#10604f'
        elif stage=='PENDING':text='核对：'+CASES[a.case][3]+'？请点黄色确认';color='#80561a'
        elif stage=='OBSERVE':text=f'确认后保持静止 · {max(0,math.ceil(observe_s(a.case)-clock+a.at))} 秒';color='#10604f'
        elif s.stop.is_set():text='输入中断，检查连接后点左下角重新连接'
        elif self.jobs:text='正在校验录像，请等待导出完成再开录'
        elif self.last:text=('记录自检通过' if self.last.meta['state']=='COMPLETE' else '待复核：'+self.last.reason)+' · '+self.last.id+' · 下轮请重新框选'
        elif ready:text='就绪 · '+GUIDE[self.case]+' · 按空格开始'
        elif not f:text=s.message if self.live else '等待模拟输入'
        elif check in ('UNSTABLE','RESELECT','INSUFFICIENT'):text='选框深度与当前画面不一致或不稳，请重新框选';color='#933741'
        elif s.trio:text='等待两版连续 10 帧空间锁定'
        else:text=GUIDE[self.case]
        if a:self.note.config(text=f'● {a.id} · 已录 {len(a.rows)} 帧 · 自动标记不代替确认 · 120 秒超时留档')
        self.cue.config(text=text,bg=color);reconnect=s.stop.is_set() and not s.worker.is_alive()
        self.start.config(text='重新连接' if reconnect else '开始记录（空格）',state='normal' if (reconnect or ready) and not self.jobs else 'disabled')
        self.mark.config(text=CASES[self.case][3],state='normal' if stage=='WAIT' else 'disabled')
        self.confirm.config(text=f'确认并观察 {observe_s(self.case)} 秒',state='normal' if stage=='PENDING' and clock-a.at>=.5 else 'disabled')
        self.undo.config(state='normal' if stage=='PENDING' else 'disabled');self.abort.config(state='normal' if a else 'disabled')
        self.reset.config(state='disabled' if a else 'normal');self.find.config(state='normal' if f and not a else 'disabled')
        self.play.config(text='导出中…' if self.jobs else '录像列表',state='disabled' if self.jobs or a else 'normal')
        self.kind.config(state='disabled' if a else 'readonly');self.duration.config(state='disabled' if a or self.case in FIXED else 'readonly')
        if clock>=getattr(self,'next_status',0.):
            self.next_status=clock+1
            try:save(s.path/'guide_status.json',dict(time=time.time(),build=BUILD,case=self.case,stage=stage,simulated=s.simulated,control=False,device=s.name,received=s.counts['received'],fps=round(hz,2),error=s.error,ready=s.ready,depth_check=check,trial=a.id if a else None))
            except OSError:pass
        self.timer=self.root.after(35,self.tick)

    def close(self):
        if self.s.active and not messagebox.askyesno('退出','退出将中止并保存本轮，是否继续？',parent=self.root):return
        self.root.after_cancel(self.timer);self.s.advance('WINDOW_CLOSED');self.s.shutdown();self.root.withdraw();self.s.worker.join(10)
        self.pool.submit(self.videos.scan);self.pool.shutdown(wait=True);self.root.destroy()

if __name__=='__main__':
    p=argparse.ArgumentParser();mode=p.add_mutually_exclusive_group();mode.add_argument('--live',action='store_true');mode.add_argument('--sim',action='store_true');args=p.parse_args()
    root=tk.Tk();root.withdraw()
    try:app=Workbench(root,live=args.live)
    except Exception as exc:messagebox.showerror('V15.15 自检失败',str(exc),parent=root);root.destroy();raise
    root.deiconify();root.lift();root.mainloop()
