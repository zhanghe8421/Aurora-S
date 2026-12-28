"""D-series trial protocol. Reuse the ordered V15.6-C raw archive writer only."""
import csv
import hashlib
import json
import math
import queue
import threading
import time
import uuid
from pathlib import Path
import numpy as np
from v15_6c.session import Recording, save, stamp
from v15_8.spatial import tracker, Spatial
from v15_7.recovery import VisualDepthRecovery
from v15_6c.recovery import Recovery

ROOT = Path(__file__).resolve().parents[1]
TAGS = ('C', 'V15.7', 'V15.8')
NAMES = dict(zip(TAGS, ('V15.6-C','V15.7','V15.8')))
BUILD = 'V15.8-D.1'
CASES = {
    'D01': ('原位返回 · 40 cm', '遮住 A，保持原位', '移开遮挡板，A 保持原位', 'A 原位可见', 'A_VISIBLE'),
    'D02': ('前移 · 40 → 35 cm', '遮住 A，前移至 35 cm', '移开遮挡板，A 留在 35 cm', 'A 已到 35 cm', 'A_NEAR_35'),
    'D03': ('前移 · 40 → 30 cm', '遮住 A，前移至 30 cm', '移开遮挡板，A 留在 30 cm', 'A 已到 30 cm', 'A_NEAR_30'),
    'D04': ('后移 · 30 → 40 cm', '遮住 A，后移至 40 cm', '移开遮挡板，A 留在 40 cm', 'A 已到 40 cm', 'A_FAR_40'),
    'D05': ('横移 · 40 cm 处右移 5 cm', '遮住 A，向画面右侧移 5 cm', '撤遮挡，保持距离 40 cm', 'A 已横移', 'A_LATERAL'),
    'D06': ('复合 · 前移及右移各 5 cm', '遮住 A，向前、向画面右侧各移 5 cm', '撤遮挡，A 保持在新位置', 'A 已复合移动', 'A_COMBINED'),
    'D07': ('移走 · 保持空场', '遮住并取走 A，勿放 B', '撤遮挡，画面内无 A、B', '确认空场', 'EMPTY_VISIBLE'),
    'D08': ('替换 · A 40 → B 30 cm', '遮住并取走 A，放相似物 B 至 30 cm', '撤遮挡，仅保留 B', '仅 B 在 30 cm', 'B_NEAR'),
    'D09': ('替换 · A、B 均 40 cm', '遮住并取走 A，将相似物 B 放在原位', '撤遮挡，仅保留 B', '仅 B 在原位', 'B_SAME_RANGE'),
    'D10': ('不遮挡 · 40 → 30 → 40 cm', '不遮挡，缓慢前移再退回', '完成往返后，停在 40 cm', '已完成往返', 'MOTION_DONE')
}
NEGATIVE = {'D07','D08','D09'}
FIELDS = 'ts_ns state reason votes depth_votes hits box z_m d7 candidate_mm ms score box_scale re_losses'.split()
EXTRA = 'route probe whole scale log_error reference_m projected_m home'.split()
HEADER = ['trial_id','frame','ts_ns','arrival_s','phase','build','selection','skipped_total','similarity','pair_ms'] + [k+'_'+c for k in TAGS for c in FIELDS] + ['V15.8_'+c for c in EXTRA]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def versions():
    files = ['v15_6b/recovery.py','v15_6c/recovery.py','v15_7/recovery.py','v15_8/spatial.py','v15_5d/stabilizer.py']
    with (ROOT/'results/v15_8/versions.csv').open(encoding='utf-8-sig') as f:
        expected = {r['file'].replace('\\','/'): r['sha256'] for r in csv.DictReader(f)}
    result = {}
    for name in files + ['v15_8/protocol.py','v15_8/bench.py','v15_8_console.py','v15_5_console.py','../Aurora_PC_V13AB/device.py']:
        result[name] = hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
        if name in files:
            require(result[name] == expected.get(name), '离线基准版本不符：'+name)
    return result


def check_models(models):
    require(tuple(models)==TAGS and tuple(map(type,models.values()))==(Recovery,VisualDepthRecovery,Spatial), '追踪算法版本或顺序错误')
    require(models['V15.8'].variant=='V15.8', '禁止使用消融配置录制')


def make_models():
    models = {k:tracker(k) for k in TAGS}
    check_models(models)
    return models


def check_row(r):
    require(list(r)==HEADER and r['build']==BUILD, '日志列或版本错误')
    for k in TAGS:
        def get(name): return r[k+'_'+name]
        state = get('state')
        require(int(get('ts_ns'))==int(r['ts_ns']), k+' 时间戳不一致')
        require(state in ('LOCK','SEARCH','CONFIRM','RESELECT','VERIFY') and get('reason'), k+' 状态缺失')
        for key in ('votes','depth_votes','hits','ms','score','re_losses'):
            require(math.isfinite(float(get(key))),k+' 数值无效：'+key)
        measured = get('z_m') not in (None,'')
        require(bool(get('box')) == (state=='LOCK'), k+' 框与状态矛盾')
        require(not measured or (state=='LOCK' and 0<float(get('z_m'))<=3), k+' 距离无效')
        require(get('d7') in ('INIT','OUTPUT','INVALID','CAUTION'), k+' 距离状态无效')
        candidate = get('candidate_mm') not in (None,'')
        require(candidate==(get('d7')=='OUTPUT') and (not candidate or (measured and 0<float(get('candidate_mm'))<=3000)),k+' 错误距离候选')
        if k=='V15.8' and get('reason').startswith('restored'):
            require(measured and min(int(get('votes')),int(get('depth_votes')))>=3 and int(get('hits'))>=4,'V15.8 恢复门控异常')


def verify_archive(path,meta):
    """Read back on disk. A missing column is not an empty result."""
    n=meta['frames'];case=meta['case']
    require(n==meta['persisted'] and n>0 and meta['build']==BUILD and meta['algorithms']==NAMES,'记录不完整')
    require(meta['versions']==versions(),'程序版本变化')
    with (path/'frames.csv').open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f);require(reader.fieldnames==HEADER,'实际 CSV 表头不完整');rows=list(reader)
    ts=np.fromfile(path/'ts.i64',dtype='<i8')
    require(len(rows)==len(ts)==n and (path/'ts.i64').stat().st_size==8*n,'时间戳数量错误')
    require(np.all((np.diff(ts)>0)&(np.diff(ts)<=350_000_000)),'时间戳间隔异常')
    for i,r in enumerate(rows):
        check_row(r)
        require(int(r['frame'])==i+1 and int(r['ts_ns'])==ts[i] and r['trial_id']==meta['trial_id'] and int(r['selection'])==meta['selection'],'试次绑定错误')
    lay=json.loads((path/'layout.json').read_text('utf8'))
    h,w=lay['depth_shape'];require(lay['bgr_shape']==[h,w,3],'图像深度未对齐')
    for file,size in [('frames.bgr',3),('depth.f32',4)]:
        require((path/file).stat().st_size==n*h*w*size,'文件长度不符：'+file)
    with np.load(path/'selection.npz') as seed:
        require(seed['bgr'].shape==(h,w,3) and seed['z_m'].shape==(h,w) and int(seed['ts_ns'])<ts[0],'初始选框数据无效')
    ev=[json.loads(x) for x in (path/'events.jsonl').read_text('utf8').splitlines()]
    require(ev==meta['events'] and all(e['trial_id']==path.name and 1<=e['frame']<=n and e['ts_ns']==ts[e['frame']-1] for e in ev),'事件绑定错误')
    valid=[e for e in ev if e['accepted'] and e['event'] not in ('PENDING','CANCEL_PENDING')]
    cues=['MOVE_CUE','STOP_CUE'] if case=='D10' else ['COVER_CUE','UNCOVER_CUE']
    require([e['event'] for e in valid]==['TRIAL_START',*cues,CASES[case][4],'TRIAL_END'],'缺少必要事件')
    confirm=meta['confirmation_frame']
    require(valid[-2]['frame']==confirm and ts[-1]-ts[confirm-1]>=6_000_000_000,'确认后观察不足')
    return rows


def summarize(rows,meta):
    cue=next(e['frame'] for e in meta['events'] if e['event'] in ('MOVE_CUE','COVER_CUE'))
    after=rows[cue:];post=rows[meta['confirmation_frame']:];result={}
    for k in TAGS:
        def locked(r):return r[k+'_state']=='LOCK'
        lost=next((j for j,r in enumerate(after) if not locked(r)),None)
        window=after[lost:] if lost is not None else []
        restored=[int(r['frame']) for r in window if r[k+'_reason'].startswith('restored')]
        candidates=lambda seq:sum(r[k+'_candidate_mm'] not in ('',None) for r in seq)
        audit=dict(post_frames=len(post),post_lock=sum(map(locked,post)),post_candidate=candidates(post),
                   first_loss=int(window[0]['frame']) if window else None,restored_frames=restored,
                   re_losses=sum(locked(a) and not locked(b) for a,b in zip(window,window[1:])),
                   after_loss_lock=sum(map(locked,window)),after_loss_candidate=candidates(window),
                   visual_only=sum(locked(r) and not r[k+'_z_m'] for r in window),
                   verify_frames=sum(r[k+'_state']=='VERIFY' for r in rows),final_state=rows[-1][k+'_state'])
        if meta['case'] in NEGATIVE:
            audit['screen']='复核接管' if lost is None or audit['after_loss_lock'] or audit['post_lock'] else '未见再接管'
        elif meta['case']=='D10':audit['screen']='移动中断' if window else '未见中断'
        else:audit['screen']='未观测到失锁' if lost is None else '恢复待核' if restored and locked(post[-1]) else '未持续恢复'
        result[k]=audit
    return result


class Trial(Recording):
    def __init__(self,s,case,duration,initial):
        self.id=case+'_'+uuid.uuid4().hex[:12];self.path=s.path/self.id;self.path.mkdir()
        self.case=case;self.seconds=duration;self.selection=s.generation;self.roi=s.roi
        self.stage='BASELINE';self.start=self.at=time.monotonic();self.started=False
        self.rows=[];self.events=[];self.confirm=None;self.error=self.reason='';self.closed=False
        self.persisted=0;self.q=queue.Queue(48);self.written=threading.Event();self.written.set()
        self.meta=dict(build=BUILD,algorithms=NAMES,versions=s.versions,case=case,scenario=CASES[case][0],trial_id=self.id,
                       simulated=s.simulated,source=s.name,selection=s.generation,roi=self.roi,created=stamp(),
                       planned_s=duration,action='motion' if case=='D10' else 'cover',state='INCOMPLETE',
                       calibration=s.meta,control=False,initialization='saved selection with reset clock at arming',
                       evidence='operator marks are not framewise identity truth')
        save(self.path/'trial.json',self.meta);np.savez(self.path/'selection.npz',**initial)
        self.file=(self.path/'frames.csv').open('w',encoding='utf-8-sig',newline='')
        self.writer=csv.DictWriter(self.file,fieldnames=HEADER);self.writer.writeheader();self.file.flush()
        try:
            with (self.path/'frames.csv').open(encoding='utf-8-sig') as f:require(next(csv.reader(f))==HEADER,'写入表头失败')
            save(self.path/'layout.json',dict(bgr_shape=list(initial['bgr'].shape),depth_shape=list(initial['z_m'].shape),bgr='uint8 BGR',depth='<f4 metres, original SDK or simulation',ts='<i8 ns',order='C'))
        except Exception:
            self.file.close();raise
        self.recorder=threading.Thread(target=self._store,name='V158-archive');self.recorder.start()

    def add(self,a,at):
        if self.error or at<self.start:return
        super().accept(a,at)
        try:
            check_row(self.rows[-1]);self.write(a,self.rows[-1])
        except (ValueError,KeyError,TypeError) as e:self.error='SCHEMA: '+str(e)
        finally:self.written.set()

    def mark(self,action,now):
        if self.stage=='PENDING' and action=='confirm' and now-self.at>=.5:
            self.event(CASES[self.case][4],now);self.confirm=len(self.rows);self.stage='OBSERVE';self.at=now;return True
        # Inherited mark only knows C-series confirmation names.
        if action=='confirm':self.event('REJECTED_confirm',now,False);return False
        return super().mark(action,now)

    def advance(self,now):
        if self.error:return self.error
        if now-self.start>120:return 'OPERATOR_TIMEOUT'
        if self.stage=='BASELINE' and now-self.start>=3:
            if len(self.rows)<10 or any(r[k+'_state']!='LOCK' or r[k+'_z_m'] is None for k in TAGS for r in self.rows[-10:]):return 'BASELINE_LOST'
            self.stage='ACTION';self.at=now;self.event('MOVE_CUE' if self.case=='D10' else 'COVER_CUE',now)
        elif self.stage=='ACTION' and now-self.at>=self.seconds:
            self.stage='WAIT';self.at=now;self.event('STOP_CUE' if self.case=='D10' else 'UNCOVER_CUE',now)
        elif self.stage=='OBSERVE' and now-self.at>=6 and self.rows[-1]['ts_ns']-self.rows[self.confirm-1]['ts_ns']>=6_000_000_000:
            return 'COMPLETE'

    def close(self,reason):
        if self.closed:return
        self.closed=True
        try:self.event('TRIAL_END',time.monotonic())
        except OSError as exc:self.error='EVENT_WRITE: '+str(exc)
        while self.recorder.is_alive():
            try:self.q.put(None,timeout=.2);break
            except queue.Full:continue
        self.recorder.join();self.file.close()
        self.meta.update(frames=len(self.rows),persisted=self.persisted,events=self.events,confirmation_frame=self.confirm,ended=stamp())
        self.reason=self.error or reason;verdict={}
        if self.reason=='COMPLETE':
            try:verdict=summarize(verify_archive(self.path,self.meta),self.meta)
            except Exception as exc:self.reason='READBACK: '+str(exc)
        self.meta.update(state='COMPLETE' if self.reason=='COMPLETE' else 'REVIEW',reason=self.reason,audit=verdict)
        lines=[BUILD+'  '+self.id+'  '+CASES[self.case][0],('模拟输入' if self.meta['simulated'] else '实物输入')+' / '+self.reason,
               '确认后不含按钮所在帧。仅检查算法状态，不代表身份真值或控制许可。']
        for k,v in verdict.items():
            lines.append(f"{NAMES[k]}：{v['screen']}；确认后锁定 {v['post_lock']}/{v['post_frames']}，距离候选 {v['post_candidate']} 帧；恢复帧 {v['restored_frames']}；再失锁 {v['re_losses']} 次；失锁后仅图像锁定 {v['visual_only']} 帧。")
        (self.path/'本轮小结.txt').write_text('\n'.join(lines),'utf-8-sig')
        save(self.path/'trial.json',self.meta)
