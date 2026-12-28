"""F-06 plus a non-controlling V15.6 shadow. Launch with 08; 07 stays unchanged."""
import time,tkinter as tk,csv,json,cv2 as cv,datetime
from tkinter import messagebox
from dataclasses import asdict
from v15_5f_06 import App,TrialSession
from v15_6b.recovery import Recovery,Options,Estimate
from v15_5d.stabilizer import Stabilizer

class Dual(TrialSession):
    def __init__(self,sim):
        self.roi_request=None;self.shadow=Recovery(Options(multiscale=True,min_appearance_votes=3,min_depth_votes=3,confirmations=4,recovery_cooldown_s=.5));self.zfilter=Stabilizer('D7')
        self.diag='';self.file=None;self.idx=0;self.generation=0;self.epoch_seen=None;self.trial_seq=0;self.active_trial_id=None;self.last_trial_id=None
        super().__init__(sim)

    def change(self,cfg,action=None):
        with self.cv:
            self.generation+=1;self.roi_request=None;self.diag='';self.shadow=Recovery(Options(multiscale=True,min_appearance_votes=3,min_depth_votes=3,confirmations=4,recovery_cooldown_s=.5));self.zfilter=Stabilizer('D7')
            if action and action[0]=='select':
                _,a,box,ep=action
                try:
                    self.shadow.select(a.ts,cv.cvtColor(a.raw,cv.COLOR_BGR2GRAY),a.preview_depth,box)
                    self.epoch_seen=ep;self.roi_request=box
                except ValueError:self.diag='纹理或同层深度不足，请重新框选'
            super().change(cfg,action)

    def start_trial(self,roi):
        super().start_trial(roi)
        self.trial_seq+=1
        self.active_trial_id=f'A04-{self.trial_seq:03d}'
        self.log_event('TRIAL_START',f'roi={roi}')

    def finish_trial(self,plan):
        trial_id=self.active_trial_id
        result=super().finish_trial(plan)
        if trial_id:
            self.log_event('TRIAL_END',f'result={result.get("result") if result else "none"}')
            self.last_trial_id=trial_id
            self.active_trial_id=None
        return result

    def log_event(self,name,note=''):
        active=bool(self.recording and self.active_trial_id)
        row=dict(event=name,trial_id=self.active_trial_id or self.last_trial_id,active_trial=active,
                 wall_time=datetime.datetime.now().astimezone().isoformat(),
                 ts_ns=(self.last[0].ts if self.last else None),
                 legacy=(self.last[0].state if self.last else 'IDLE'),
                 shadow=(getattr(self.last[0],'shadow',None).state if self.last and getattr(self.last[0],'shadow',None) else 'IDLE'),note=note)
        if not active and name not in ('TRIAL_START','TRIAL_END'):
            row['event_status']='REJECTED_NO_ACTIVE_TRIAL'
        else:
            row['event_status']='ACCEPTED'
        with (self.path/'operator_events.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
        return row

    def process(self):
        accept0,write0=self.observer.accept,self.observer.write
        def accept(a,ep,rev):
            accept0(a,ep,rev);start=time.perf_counter()
            if self.epoch_seen!=ep:self.roi_request=None
            if self.roi_request and a.ts>self.shadow.ts:
                outcome=self.shadow.update(a.ts,cv.cvtColor(a.raw,cv.COLOR_BGR2GRAY),a.preview_depth)
            else:outcome=Estimate('IDLE','not_initialized')
            # D7 receives a binary support pass after the separate multi-core check, not a nine-point count.
            filtered=self.zfilter.update(a.ts/1e9,None if outcome.depth_m is None else 1000*outcome.depth_m,outcome.box,outcome.state=='LOCK',9,self.generation)
            a.shadow=outcome;a.ncores=len(self.shadow.cores);a.message=self.diag
            a.parallel=dict(ts_ns=a.ts,selection=self.generation,epoch=ep,legacy=a.state,legacy_box=json.dumps(a.box),legacy_z=a.comparison[-1].values[0],
                            ncores=a.ncores,**asdict(outcome),aux_d7_state=filtered.state,aux_d7_mm=filtered.mm,
                            aux_candidate_mm=filtered.mm if filtered.state=='OUTPUT' else None,shadow_ms=(time.perf_counter()-start)*1000)
        def write(a):
            write0(a)
            if self.file is None:
                self.file=(self.path/'v156_shadow.csv').open('w',encoding='utf-8-sig',newline='');self.writer=csv.DictWriter(self.file,fieldnames=list(a.parallel));self.writer.writeheader()
            self.writer.writerow(a.parallel);self.idx+=1
            if self.idx%15==1:self.file.flush()
        self.observer.accept=accept;self.observer.write=write
        try:super().process()
        finally:
            if self.file:self.file.close()

class Compare(App):
    def __init__(self,root,sim=None):
        super().__init__(root,sim)
        self.return_pending=False;self.replace_pending=False
        bar=tk.Frame(root,bg='#0a1726');bar.pack(side='bottom',fill='x',pady=3)
        self.btn_a1=tk.Button(bar,text='A04-1 原目标移走',command=lambda:self.session.log_event('A04-1 原目标移走'),font=('Microsoft YaHei UI',-11),padx=7,pady=3)
        self.btn_a1.pack(side='left',padx=3)
        self.btn_a2=tk.Button(bar,text='A04-2 相似目标替换',command=self.mark_replace,font=('Microsoft YaHei UI',-11),padx=7,pady=3)
        self.btn_a2.pack(side='left',padx=3)
        self.btn_return=tk.Button(bar,text='原目标返回（第一次点击待确认）',command=self.mark_return,font=('Microsoft YaHei UI',-11),padx=7,pady=3)
        self.btn_return.pack(side='left',padx=3)
        self.btn_end=tk.Button(bar,text='实验结束（需要确认）',command=self.mark_end,font=('Microsoft YaHei UI',-11),padx=7,pady=3)
        self.btn_end.pack(side='left',padx=3)
        self.status.config(text='事件按钮已加入：原目标返回和实验结束均需要二次确认')

    def mark_return(self):
        if not self.session.recording:
            self.session.log_event('原目标返回无效点击','当前没有正在记录的遮挡轮次')
            self.status.config(text='当前没有活动试验，原目标返回未记录为有效事件。')
            return
        if not self.return_pending:
            self.session.log_event('原目标返回待确认', '第一次点击，仅记录意图；请确认目标已经出现在画面中后再次点击')
            self.return_pending=True
            self.btn_return.config(text='确认原目标已返回（第二次点击）',bg='#ffd36b')
            self.status.config(text='已记录“返回待确认”。只有确认原目标已出现在画面中后，再点击一次。')
        else:
            self.session.log_event('原目标返回确认', '操作员确认原目标已返回画面')
            self.return_pending=False
            self.btn_return.config(text='原目标返回（第一次点击待确认）',bg='SystemButtonFace')
            self.status.config(text='已确认原目标返回。继续保持画面，等待恢复判定；不会自动结束实验。')

    def mark_replace(self):
        if not self.session.recording:
            self.session.log_event('相似目标替换无效点击','当前没有正在记录的遮挡轮次')
            self.status.config(text='当前没有活动试验，相似目标替换未记录为有效事件。')
            return
        if not self.replace_pending:
            self.session.log_event('A04-2 相似目标已放入待确认', '第一次点击，仅记录替换意图')
            self.replace_pending=True
            self.btn_a2.config(text='确认相似目标已放入（第二次点击）',bg='#ffd36b')
            self.status.config(text='已记录替换待确认。确认相似目标确实出现在画面中后，再点击一次。')
        else:
            self.session.log_event('A04-2 相似目标替换确认', '操作员确认相似目标已放入画面')
            self.replace_pending=False
            self.btn_a2.config(text='A04-2 相似目标替换',bg='SystemButtonFace')
            self.status.config(text='已确认相似目标替换。继续观察，不会自动结束实验。')

    def mark_end(self):
        question='确认要结束实验吗？\n如果目标还没有返回，请点击“否”。'
        if messagebox.askyesno('确认结束实验',question):
            self.session.log_event('实验结束确认','操作员确认结束；不会把未返回目标计为恢复失败')
            self.status.config(text='已记录实验结束确认；请等待当前试验数据写盘后再关闭窗口。')
        else:
            self.session.log_event('实验结束取消','操作员取消结束')
            self.status.config(text='已取消结束，实验继续。')

    def connect(self):
        self.session=Dual(self.sim);self.started=time.monotonic();self.phase='select';self.roi=None;self.current=None;self.history.clear();self.stamp=None
        self.root.title('Aurora S  /  V15.6-B 严格门控遮挡对照 · 绿色原版 · 蓝色多区域（不接管）'+('  /  模拟' if self.sim else ''))
    def draw(self,a):
        super().draw(a);e=a.shadow
        if e.box:
            X,Y,W,H=self.rect;h,w=a.raw.shape[:2];x,y,r,b=e.box
            self.canvas.create_rectangle(X+x*W/w-3,Y+y*H/h-3,X+r*W/w+3,Y+b*H/h+3,outline='#45cfff',width=2,tags='shadow')
    def go(self):
        if self.phase=='ready' and (not self.current or self.current[0].shadow.state!='LOCK'):
            self.status.config(text='请等蓝框锁定，或重新框选纸盒有文字的部分。');return
        super().go()
    def tick(self):
        super().tick()
        if self.current:
            a=self.current[0];e=a.shadow
            self.detail.config(text=f'绿色原版：{a.state}     蓝色 V15.6：{e.state}    纹理票 {e.votes}/{a.ncores}    深度票 {e.depth_votes}    '+(a.message or '只观察，不接管'))
            if self.phase=='ready' and e.state!='LOCK':self.run.config(state='disabled')
    def stop_trial(self,abort=None):
        self.plan['comparison']='v156_shadow.csv, join by ts_ns; original trial.json describes legacy only'
        super().stop_trial(abort)
        if not abort:self.status.config(text='本轮记录已保存，旧版评分见 trial.json。蓝框需复核，可从菜单选择下一时长。')

if __name__=='__main__':
    root=tk.Tk();app=Compare(root);root.mainloop()
