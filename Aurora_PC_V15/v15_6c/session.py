"""Operator-bound recordings. Never write through a controller. Timestamps are from the matched pair."""
from collections import deque
from datetime import datetime
from pathlib import Path
import csv,json,math,shutil,time,uuid,threading,queue
import numpy as np
import cv2 as cv
from v15_5e_console import CompareSession
from fusion import Config
from v15_5d.stabilizer import Stabilizer
from v15_6c.recovery import tracker

CASES={
 'C01':('原物原位返回','遮住 A，保持原物不动','移开遮挡板，让 A 重新可见','原物 A 已可见','A_VISIBLE'),
 'C02':('原物移位返回','遮住 A，轻移原物','移开遮挡板，让移位后的 A 可见','移位后的 A 已可见','A_MOVED_VISIBLE'),
 'C04':('移走不返回','遮挡并取走 A，不放其他物体','移开遮挡板，保持空场','确认画面中没有 A 或 B','EMPTY_VISIBLE'),
 'C05':('相似物替换','遮挡，取走 A，放入 B','移开遮挡板，只保留 B','确认只有 B，没有 A','B_VISIBLE')}


def stamp():return datetime.now().astimezone().isoformat()
def save(path,data):
    temp=path.with_suffix('.part');temp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),'utf8');temp.replace(path)

def overlap(a,b):
    if not a:return 0.
    x,y,r,s=a;u,v,j,k=b;v0=max(0,min(r,j)-max(x,u))*max(0,min(s,k)-max(y,v))
    return v0/((r-x)*(s-y)+(j-u)*(k-v)-v0)

class Recording:
    def __init__(self,session,case,seconds):
        self.id=case+'_'+uuid.uuid4().hex[:12];self.path=session.path/self.id;self.path.mkdir()
        self.case=case;self.seconds=seconds;self.roi=session.roi;self.selection=session.generation
        self.stage='BASELINE';self.start=time.monotonic();self.at=self.start;self.rows=[];self.events=[];self.confirm=None
        self.reason='';self.written=threading.Event();self.written.set();self.closed=False;self.error='';self.started=False
        self.meta=dict(trial_id=self.id,case=case,scenario=CASES[case][0],planned_s=seconds,roi=self.roi,selection=self.selection,
                       simulated=session.simulated,created=stamp(),state='INCOMPLETE',source=session.name,calibration=session.meta,
                       evidence='operator markers are not physical onset truth; timestamps refer to last processed frame')
        save(self.path/'trial.json',self.meta)
        np.savez(self.path/'selection.npz',**session.initial)
        self.file=(self.path/'frames.csv').open('w',encoding='utf-8-sig',newline='');self.writer=None

        self.q=queue.Queue(48);self.persisted=0
        self.recorder=threading.Thread(target=self._store,name='C-archive');self.recorder.start()

    def _store(self):
        # One ordered output stream per modality. Never drop silently under disk pressure.
        try:
            with (self.path/'frames.bgr').open('wb') as rgb,(self.path/'depth.f32').open('wb') as depth,(self.path/'ts.i64').open('wb') as stamps:
                while True:
                    packet=self.q.get()
                    if packet is None:break
                    a,row=packet
                    if self.writer is None:
                        save(self.path/'layout.json',dict(bgr_shape=list(a.raw.shape),depth_shape=list(a.original_z.shape),
                             bgr='uint8',depth='<f4 metres, original SDK',ts='<i8 nanoseconds',order='C, one frame per frames.csv row'))
                        self.writer=csv.DictWriter(self.file,fieldnames=list(row));self.writer.writeheader()
                    rgb.write(a.raw.tobytes());depth.write(a.original_z.astype('<f4',copy=False).tobytes())
                    stamps.write(np.int64(a.ts).tobytes());self.writer.writerow(row);self.persisted+=1
                    if self.persisted%15==0:self.file.flush()
        except Exception as exc:
            self.error='WRITE_FAILED: '+str(exc)

    def event(self,name,now,accepted=True):
        row=dict(trial_id=self.id,case=self.case,event=name,stage=self.stage,accepted=accepted,time=stamp(),
                 t_s=now-self.start,ts_ns=self.rows[-1]['ts_ns'] if self.rows else None,frame=len(self.rows))
        self.events.append(row)
        with (self.path/'events.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')

    def accept(self,a,at):
        if at<self.start:return
        row=dict(trial_id=self.id,frame=len(self.rows)+1,ts_ns=int(a.ts),arrival_s=at-self.start,phase=self.stage,**a.dual)
        self.written.clear();self.rows.append(row);a.record=(self,row)
        if not self.started:
            self.started=True;self.event('TRIAL_START',time.monotonic())
        if len(self.rows)>1 and row['ts_ns']-self.rows[-2]['ts_ns']>350000000:self.error='FRAME_GAP'
        if self.selection!=row['selection']:self.error='SELECTION_CHANGED'

    def write(self,a,row):
        try:self.q.put_nowait((a,row))
        except queue.Full:self.error='ARCHIVE_BACKLOG'

    def mark(self,action,now):
        # No target label is passed to the trackers.
        if self.stage=='WAIT' and action=='mark':
            self.event('PENDING',now);self.stage='PENDING';self.at=now;return True
        if self.stage=='PENDING' and action=='undo':
            self.event('CANCEL_PENDING',now);self.stage='WAIT';self.at=now;return True
        if self.stage=='PENDING' and action=='confirm' and now-self.at>=.5:
            self.event(CASES[self.case][4],now);self.confirm=len(self.rows);self.stage='OBSERVE';self.at=now;return True
        self.event('REJECTED_'+action,now,False);return False

    def advance(self,now):
        # Hardware-time guards are checked independently of UI timing.
        if self.error:return self.error
        if now-self.start>120:return 'OPERATOR_TIMEOUT'
        if self.stage=='BASELINE' and now-self.start>=3:
            if len(self.rows)<10 or not all(r['B_state']==r['C_state']=='LOCK' for r in self.rows[-10:]):return 'BASELINE_LOST'
            self.stage='COVER';self.at=now;self.event('COVER_CUE',now)
        elif self.stage=='COVER' and now-self.at>=self.seconds:
            self.stage='WAIT';self.at=now;self.event('UNCOVER_CUE',now)
        elif self.stage=='OBSERVE' and now-self.at>=6 and len(self.rows)>self.confirm:
            if self.rows[-1]['ts_ns']-self.rows[self.confirm-1]['ts_ns']>=6_000_000_000:return 'COMPLETE'
        return None

    def close(self,reason):
        if self.closed:return
        self.closed=True;self.event('TRIAL_END',time.monotonic())
        while self.recorder.is_alive():
            try:self.q.put(None,timeout=.2);break
            except queue.Full:continue
        self.recorder.join();self.file.close()
        if self.persisted!=len(self.rows):reason='INCOMPLETE_ARCHIVE'
        self.reason=reason=self.error or reason
        self.meta['persisted']=self.persisted
        self.meta.update(state='COMPLETE' if reason=='COMPLETE' else 'REVIEW',reason=reason,frames=len(self.rows),
                         confirmation_frame=self.confirm,ended=stamp(),events=self.events)
        verdict={};positive=self.case in ('C01','C02')
        if self.meta['state']=='COMPLETE':
            cue=next(e['frame'] for e in self.events if e['event']=='COVER_CUE')
            pre=self.rows[:cue];post=self.rows[self.confirm:];after=self.rows[cue:]
            explicit_loss=any(r['similarity']<.55 for r in after)
            self.meta['scene_change_proxy']=explicit_loss
            for k in ('B','C'):
                locked=lambda r:r[k+'_state']=='LOCK'
                window=[r for r in post if locked(r)];lost=next((j for j,r in enumerate(after) if not locked(r)),None)
                segment=after[lost:] if lost is not None else []
                restored=next((r for r in segment if r[k+'_reason']=='restored'),None)
                result=dict(post_frames=len(post),post_lock=len(window),post_candidate=sum(r[k+'_candidate_mm'] is not None for r in post),
                    lost_after_cue=lost is not None,restorations=sum(r[k+'_reason']=='restored' for r in segment),
                    first_restored_frame=restored['frame'] if restored else None,final_state=post[-1][k+'_state'],
                    post_reference_overlap=sum(r[k+'_iou']>=.60 for r in window),
                    candidate_after_loss=sum(r[k+'_candidate_mm'] is not None for r in segment),
                    confirm_offset_ms=(restored['ts_ns']-self.rows[self.confirm-1]['ts_ns'])/1e6 if restored else None)
                if not explicit_loss or lost is None:outcome='REVIEW'
                elif positive:
                    sustained=all(locked(r) and (self.case=='C02' or r[k+'_iou']>=.6) for r in post[-3:])
                    outcome='RETURN_CANDIDATE' if restored and sustained else 'RETURN_UNCONFIRMED'
                else:outcome='CHECK_TAKEOVER' if window or result['restorations'] else 'NO_TAKEOVER_OBSERVED'
                result['screen']=outcome;verdict[k]=result
        self.meta['audit']=verdict;save(self.path/'trial.json',self.meta)
        text=['V15.6-C | '+self.id+'  '+CASES[self.case][0], '记录：'+self.meta['state']+' / '+reason,
              '确认后的观察不含按钮所在帧。确认是操作员标记，不是目标真实出现时间。']
        for k,r in verdict.items():
            text.append(f"{k}：确认后锁定 {r['post_lock']}/{r['post_frames']} 帧，距离候选 {r['post_candidate']} 帧；失锁后重锁 {r['restorations']} 次；末态 {r['final_state']}；筛查 {r['screen']}")
        text.append('只做筛查，身份与实际出现时间须结合原帧复核。尚未接入控制。')
        (self.path/'本轮小结.txt').write_text('\n'.join(text),'utf-8-sig')

class GuidedSession(CompareSession):
    def __init__(self,sim=None):
        self.simulated=sim is not None;self.generation=0;self.roi=None;self.epoch_seen=None;self.active=None;self.finished=None
        self.buffer={};self.initial=None;self.ready=0;self.why='';self.models={};self.zfilters={}
        super().__init__('192.168.11.1',Config(),'V156C_SIM' if self.simulated else 'V156C_LIVE',source=sim)

    def emit(self,key,value):
        if key=='aligned':
            with self.cv:
                self.buffer[value[0]]=(time.monotonic(),value[2]);
                if len(self.buffer)>24:self.buffer.pop(next(iter(self.buffer)))
        super().emit(key,value)

    def select_box(self,a,epoch,roi):
        with self.cv:
            if self.active or epoch!=self.epoch or self.stop.is_set():raise RuntimeError('记录中或输入已断开')
            g=cv.cvtColor(a.raw,cv.COLOR_BGR2GRAY);models={k:tracker(k) for k in ('B','C')}
            for model in models.values():model.select(a.ts,g,a.preview_depth,roi)
            self.generation+=1;self.models=models;self.roi=tuple(roi);self.epoch_seen=epoch;self.ready=0
            self.initial=dict(ts_ns=a.ts,bgr=a.raw,z_m=a.preview_depth);self.zfilters={k:Stabilizer('D7') for k in models}
            x,y,r,b=roi;self.ref=g[y:b,x:r].copy()
            super().change(self.cfg,('select',a,self.roi,epoch))

    def begin(self,case,seconds):
        if case not in CASES or seconds not in (.5,1.,2.,3.,4.,5.):raise ValueError('测试选项无效')
        if shutil.disk_usage(self.path).free<2*1024**3:raise ValueError('请预留至少 2 GB 空间')
        with self.cv:
            if self.active or self.ready<10 or not self.view()[0]:raise ValueError('请等待 B 与 C 连续锁定并获得深度')
            self.active=Recording(self,case,seconds);return self.active

    def operator_action(self,act):
        with self.cv:
            if not self.active or not self.view()[0] or not self.active.started:return False
            return self.active.mark(act,time.monotonic())

    def advance(self,abort=None):
        with self.cv:
            a=self.active
            if not a:return None
            problem=abort or ('STREAM_LOST' if not self.view()[0] else a.advance(time.monotonic()))
            if not problem:return None
            self.active=None;self.ready=0;self.finished=a;self.roi=None;self.models={};self.initial=None
            if not self.stop.is_set():super().change(self.cfg,('clear',))
        if not a.written.wait(3):problem='WRITE_TIMEOUT'
        with self.io:
            a.close(a.error or problem)
        return a

    def process(self):
        self.io=threading.RLock();accept0,write0=self.observer.accept,self.observer.write
        def accept(a,ep,rev):
            accept0(a,ep,rev);at,raw=self.buffer.pop(a.ts);a.original_z=raw
            if self.epoch_seen!=ep:self.roi=None;self.models={}
            a.dual=dict(selection=self.generation,legacy=a.state);a.outcomes={};ready=bool(self.models)
            if self.models:
                g=cv.cvtColor(a.raw,cv.COLOR_BGR2GRAY);x,y,r,b=self.roi
                a.dual['similarity']=float(cv.matchTemplate(g[y:b,x:r],self.ref,cv.TM_CCOEFF_NORMED)[0,0])
                for k,m in self.models.items():
                    before=time.perf_counter_ns();e=m.update(a.ts,g,a.preview_depth);a.outcomes[k]=e
                    f=self.zfilters[k].update(a.ts/1e9,1000*e.depth_m if e.depth_m is not None else None,e.box,e.state=='LOCK',9,self.generation)
                    ready=ready and e.state=='LOCK' and e.depth_m is not None
                    vals=dict(state=e.state,reason=e.reason,votes=e.votes,depth_votes=e.depth_votes,hits=e.confirmations,box=e.box,iou=overlap(e.box,self.roi),z_m=e.depth_m,d7=f.state,candidate_mm=f.mm if f.state=='OUTPUT' else None,ms=(time.perf_counter_ns()-before)/1e6)
                    a.dual.update({k+'_'+key:v for key,v in vals.items()})
            self.ready=min(10,self.ready+1) if ready else 0
            if self.active:
                if not self.models:self.active.error='EPOCH_CHANGED'
                else:self.active.accept(a,at)
        def write(a):
            write0(a)
            if hasattr(a,'record'):
                trial,row=a.record
                try:
                    with self.io:
                        if not trial.closed:trial.write(a,row)
                except Exception:
                    trial.error='WRITE_FAILED';raise
                finally:trial.written.set()
        self.observer.accept=accept;self.observer.write=write
        try:super().process()
        finally:
            if self.active:self.advance('WORKER_STOPPED')
