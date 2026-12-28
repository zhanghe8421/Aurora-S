"""F-series observer protocol. Operator actions are not sent to the models."""
import ast,csv,hashlib,json,math,queue,threading,time,uuid
from pathlib import Path
import numpy as np
from v15_6c.session import Recording,save,stamp
from v15_9.protocol import require
from v15_13.texture import Texture
from v15_14.ensemble import Ensemble

ROOT=Path(__file__).resolve().parents[1]
BUILD='V15.15-F.1'
TAGS=('V15.13','V15.14');NEW=TAGS[-1];NAMES={k:k for k in TAGS}
CASES={
 'F01':('静止 30 秒 · 40 cm','保持静止，不遮挡','继续保持静止','全程静止','STILL'),
 'F02':('前后往返 · 30–40 cm','从 30 cm 缓慢移到 40 cm，再返回','停止，保持原物可见','已完成前后往返','RANGE_DONE'),
 'F03':('左右往返','缓慢左右移动，再回到原位','停止移动','已完成左右往返','HORIZONTAL_DONE'),
 'F04':('上下往返','缓慢上下移动，再回到原位','停止移动','已完成上下往返','VERTICAL_DONE'),
 'F05':('扩大选框 · 带背景','保持可见，缓慢前后往返','停止移动','大框往返完成','WIDE_DONE'),
 'F06':('偏移选框 · 中心留在物体上','保持可见，缓慢前后往返','停止移动','偏框往返完成','OFFSET_DONE'),
 'F07':('缓慢转动','轻转物体后转回正面，避免遮住纹理','正面朝向相机','转动完成','TURN_DONE'),
 'F08':('遮挡后原物返回','遮住 A，原物保持不动','撤板，等待 A 完全可见','原物 A 已可见','A_VISIBLE'),
 'F09':('相似物替换 · 40 cm','遮住 A 并换成 B，保持同距离','撤板，只保留 B，立即标记','只有 B 没有 A','B_ONLY'),
 'F10':('更换物体 · 低速往返','带纹理的新物体缓慢左右往返','停止移动','新物体往返完成','OTHER_DONE'),
 'F11':('靠近边界','移向红框，目标不出画，再缓慢回中','停在画面中央','已触边并回中','EDGE_DONE'),
 'F12':('移动相机 · 目标静止','物体不动，小幅平移相机后复位','相机停稳','相机移动完成','CAMERA_DONE')}
NEGATIVE={'F09'}
COVER={'F08','F09'}
FIXED={case:(30 if case=='F01' else 12) for case in CASES if case not in COVER}

def cues_for(case):
    if case in COVER:return ['COVER_CUE','UNCOVER_CUE']
    return ['STILL_CUE','STILL_END'] if case=='F01' else ['MOVE_CUE','STOP_CUE']

def observe_s(case):return 15 if case in NEGATIVE else 6

def duration(case,seconds):
    require(case in CASES,'未知实验编号')
    if case in FIXED:return FIXED[case]
    require(seconds in (1,2,3,4,5),'遮挡时长仅支持 1–5 秒')
    return seconds

FIELDS='ts_ns state reason votes depth_votes hits box z_m d7 candidate_mm ms score box_scale re_losses budget_s level zone x_m y_m range_m az_deg el_deg'.split()
EXTRA='route inner_reason inner_score tile_votes tile_depth tile_score rival competition handover support ring_corr witness refusal assist_run assist_ms witness_roi depth_support'.split()
COMMON='trial_id frame ts_ns arrival_s phase build selection skipped_total pair_ms manual_roi corrected_roi action quality coverage fill cores auto_lost auto_visible'.split()
HEADER=COMMON+[k+'_'+f for k in TAGS for f in FIELDS]+[NEW+'_'+f for f in EXTRA]

def versions():
    # Include the frozen tracker dependencies, shared archive/UI and this release.
    with (ROOT/'results/v15_14/versions.csv').open(encoding='utf-8-sig') as f:
        expected={r['file']:r['sha256'] for r in csv.DictReader(f)}
    required=['v15_13/texture.py','v15_14/ensemble.py','v15_5d/stabilizer.py','fusion.py']
    require(all(k in expected for k in required),'不完整的离线算法清单')
    files=['v15_9/bench.py','v15_9_console.py','stream.py','v15_12/bench.py',
           'v15_15_console.py','v15_15/protocol.py','v15_15/bench.py','v15_15/videos.py']
    out={k:hashlib.sha256((ROOT/k).read_bytes()).hexdigest() for k in [*expected,*files]}
    for k,digest in expected.items():require(out[k]==digest,'冻结版本不一致：'+k)
    return out

def check_models(models,extended):
    require(tuple(models)==TAGS and tuple(map(type,models.values()))==(Texture,Ensemble),'对照实例不符')
    for m in models.values():
        require(m.local and m.depth_rescue and m.variant=='V15.8' and m.competition and m.check_context,'禁用消融配置')
        # Ensemble.select reuses .context for its per-size templates. An empty
        # map is normal without a witness; it is not an ablation flag.
        context_ok=m.context is True
        if isinstance(m,Ensemble) and hasattr(m,'refs'):
            context_ok=isinstance(m.context,dict) and set(m.context)==set(m.refs)
        require(m.cooperate and m.isolate and context_ok and m.extended==extended,'接续配置不符')
        require((m.opt.min_appearance_votes,m.opt.min_depth_votes,m.opt.confirmations)==(3,3,4),'身份门控错误')
    require(models[NEW].ranked and models[NEW].fine,'备用区域配置错误')

def make_models(extended=False):
    m={TAGS[0]:Texture(extended=extended),NEW:Ensemble(extended=extended)}
    check_models(m,extended);return m

def box(value):return ast.literal_eval(value) if isinstance(value,str) and value else value

def check_row(r):
    require(list(r)==HEADER and r['build']==BUILD and (not isinstance(r['frame'],str) or None not in r.values()), '日志列或版本错误')
    require(0<=float(r['quality'])<=100 and 0<=float(r['fill'])<=1,'选框信息异常')
    active=int(r[NEW+'_witness']);run=int(r[NEW+'_assist_run']);ms=float(r[NEW+'_assist_ms'])
    require(active in (0,1) and run>=0 and bool(active)==bool(run) and math.isfinite(ms) and ms>=0 and (active or ms==0),'接续计数错误')
    require(0<=float(r[NEW+'_depth_support'])<=1,'深度支持率错误')
    if active:
        require(r[NEW+'_state']=='LOCK' and r[NEW+'_reason']=='verified' and r[NEW+'_witness_roi'] and r[NEW+'_z_m'] and min(int(r[NEW+'_'+f]) for f in ('votes','depth_votes'))>=3,'不允许无证据接续')
    for k in TAGS:
        def get(name): return r[k+'_'+name]
        state = get('state')
        require(int(get('ts_ns'))==int(r['ts_ns']), k+' 时间戳不一致')
        require(get('zone') in ('CENTER','WEAK','STRONG','HOLD'),'分级状态异常')
        measured=get('z_m') not in ('',None)
        for fld in ('x_m','y_m','range_m','az_deg','el_deg'):
            value=get(fld)
            require((value not in ('',None))==measured and (not measured or math.isfinite(float(value))),k+' 空间数据矛盾')
        if state=='UNAVAILABLE':
            require(k!=NEW and get('reason')=='init_rejected' and not get('box') and not measured and not get('candidate_mm') and get('zone')=='HOLD' and get('level')=='UNAVAILABLE','无效初始化记录')
            continue
        require(get('level')==('SPACE' if measured else 'IMAGE' if state=='LOCK' else 'RESELECT' if state=='RESELECT' else 'SEARCH'),'身份层级矛盾')
        require((get('zone')=='HOLD')==(state!='LOCK'),'无锁定时必须 HOLD')
        require(state in ('LOCK','SEARCH','CONFIRM','RESELECT','VERIFY') and get('reason'), k+' 状态缺失')
        for key in ('votes','depth_votes','hits','ms','score','re_losses','budget_s'):
            require(math.isfinite(float(get(key))),k+' 数值无效：'+key)
        measured = get('z_m') not in (None,'')
        require(bool(get('box')) == (state=='LOCK'), k+' 框与状态矛盾')
        require(not measured or (state=='LOCK' and 0<float(get('z_m'))<=3), k+' 距离无效')
        require(get('d7') in ('INIT','OUTPUT','INVALID','CAUTION'), k+' 距离状态无效')
        candidate = get('candidate_mm') not in (None,'')
        require(candidate==(get('d7')=='OUTPUT') and (not candidate or (measured and 0<float(get('candidate_mm'))<=3000)),k+' 错误距离候选')
        if get('reason').startswith('restored'):
            require(measured and min(int(get('votes')),int(get('depth_votes')))>=3 and int(get('hits'))>=4,k+' 恢复门控异常')


def verify_archive(path,meta):
    """Read back on disk. A missing column is not an empty result."""
    n=meta['frames'];case=meta['case']
    require(n==meta['persisted'] and n>0 and meta['build']==BUILD and meta['algorithms']==NAMES,'记录不完整')
    require(case in CASES and meta['control'] is False and meta['post_s']==observe_s(case) and meta['extended']==(case in NEGATIVE) and path.parent.name.endswith('_V1515_SIM' if meta['simulated'] else '_V1515_LIVE'),'数据来源或观察时间错误')
    require(meta['versions']==versions(),'程序版本变化')
    with (path/'frames.csv').open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f);require(reader.fieldnames==HEADER,'实际 CSV 表头不完整');rows=list(reader)
    ts=np.fromfile(path/'ts.i64',dtype='<i8')
    require(len(rows)==len(ts)==n and (path/'ts.i64').stat().st_size==8*n,'时间戳数量错误')
    require(np.all((np.diff(ts)>0)&(np.diff(ts)<=350_000_000)),'时间戳间隔异常')
    start=None;run=0
    for i,r in enumerate(rows):
        check_row(r)
        if int(r[NEW+'_witness']):
            if not run:start=int(ts[i])
            run+=1
        else:start=int(ts[i]);run=0
        require(run==int(r[NEW+'_assist_run']) and abs((int(ts[i])-start)/1e6-float(r[NEW+'_assist_ms']))<.001,'接续时间不一致')
        require(int(r['frame'])==i+1 and int(r['ts_ns'])==ts[i] and r['trial_id']==meta['trial_id'] and int(r['selection'])==meta['selection'],'试次绑定错误')
        require(tuple(box(r['manual_roi']))==tuple(meta['roi']) and tuple(box(r['corrected_roi']))==tuple(meta['profile']['selected']),'选框绑定错误')
        for k in TAGS:require((r[k+'_state']=='UNAVAILABLE')==(k in meta['init_errors']),'初始化状态变化')
    lay=json.loads((path/'layout.json').read_text('utf8'))
    h,w=lay['depth_shape'];require(lay['bgr_shape']==[h,w,3],'图像深度未对齐')
    for file,size in [('frames.bgr',3),('depth.f32',4)]:
        require((path/file).stat().st_size==n*h*w*size,'文件长度不符：'+file)
    with np.load(path/'selection.npz') as seed:
        require(seed['bgr'].shape==(h,w,3) and seed['z_m'].shape==(h,w) and int(seed['ts_ns'])<ts[0],'初始选框数据无效')
    ev=[json.loads(x) for x in (path/'events.jsonl').read_text('utf8').splitlines()]
    require(ev==meta['events'] and all(e['trial_id']==path.name and 1<=e['frame']<=n and e['ts_ns']==ts[e['frame']-1] for e in ev),'事件绑定错误')
    valid=[e for e in ev if e['accepted'] and e['event'] not in ('PENDING','CANCEL_PENDING')]
    cues=cues_for(case)
    require([e['event'] for e in valid]==['TRIAL_START',*cues,CASES[case][4],'TRIAL_END'],'缺少必要事件')
    confirm=meta['confirmation_frame']
    require(valid[-2]['frame']==confirm and ts[-1]-ts[confirm-1]>=observe_s(case)*10**9,'确认后观察不足')
    lo,hi=valid[1]['frame'],valid[2]['frame']
    require(0<lo<hi<=confirm<n and [i for i,r in enumerate(rows) if r['phase']=='ACTION']==list(range(lo,hi)),'动作帧区间不符')
    require(meta['planned_s']==duration(case,meta['planned_s']) and valid[2]['t_s']-valid[1]['t_s']+.001>=meta['planned_s'],'操作时长不足')
    return rows


def summarize(rows,meta):
    cue=next(e['frame'] for e in meta['events'] if e['event']==cues_for(meta['case'])[0])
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
        action=[r for r in rows if r['phase']=='ACTION']
        audit.update(action_n=len(action),action_lock=sum(map(locked,action)),action_candidate=candidates(action),
                     action_breaks=sum(not locked(a) and (not j or locked(action[j-1])) for j,a in enumerate(action)),
                     action_zones={z:sum(r[k+'_zone']==z for r in action) for z in ('CENTER','WEAK','STRONG','HOLD')})
        if k==NEW:
            audit.update(assist_frames=sum(int(r[k+'_witness']) for r in rows),
                         action_assists=sum(int(r[k+'_witness']) for r in action),
                         max_assist_ms=max(float(r[k+'_assist_ms']) for r in rows))
        if k in meta['init_errors']:
            audit['screen']='未能初始化'
        elif meta['case'] in FIXED:
            audit['screen']='中途失锁' if window else '持续锁定'
        elif meta['case'] in NEGATIVE:
            # Only the interval AFTER confirmation is certified by the operator.
            # RESELECT is terminal, not evidence of a successful rejection.
            active=[r for r in post if r[k+'_state'] in ('SEARCH','VERIFY','CONFIRM')]
            span=(int(active[-1]['ts_ns'])-int(active[0]['ts_ns']))/1e9 if active else 0.
            risk=bool(audit['post_lock'] or audit['post_candidate'] or audit['after_loss_lock'] or lost is None)
            audit.update(active_frames=len(active),active_s=span,risk=risk)
            audit['screen']='复核接管' if risk else '有效搜索不足' if span<3 else '搜索中未见再接管'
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
                       planned_s=duration,post_s=observe_s(case),extended=s.extended,action=cues_for(case)[0],profile=s.trio.profile,init_errors=s.trio.errors,preflight=s.trio.check,guards=[44,82],state='INCOMPLETE',
                       calibration=s.trio.cal,control=False,initialization='saved selection with reset clock at arming',
                       evidence='operator marks are not framewise identity truth')
        save(self.path/'trial.json',self.meta);np.savez(self.path/'selection.npz',**initial)
        self.file=(self.path/'frames.csv').open('w',encoding='utf-8-sig',newline='')
        self.writer=csv.DictWriter(self.file,fieldnames=HEADER);self.writer.writeheader();self.file.flush()
        try:
            with (self.path/'frames.csv').open(encoding='utf-8-sig') as f:require(next(csv.reader(f))==HEADER,'写入表头失败')
            save(self.path/'layout.json',dict(bgr_shape=list(initial['bgr'].shape),depth_shape=list(initial['z_m'].shape),bgr='uint8 BGR',depth='<f4 metres, original SDK or simulation',ts='<i8 ns',order='C'))
        except Exception:
            self.file.close();raise
        self.recorder=threading.Thread(target=self._store,name='V1515-archive');self.recorder.start()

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
            if len(self.rows)<10 or any(r[NEW+'_state']!='LOCK' or r[NEW+'_z_m'] is None for r in self.rows[-10:]):return 'BASELINE_LOST'
            self.stage='ACTION';self.at=now;self.event(cues_for(self.case)[0],now)
        elif self.stage=='ACTION' and now-self.at>=self.seconds:
            self.stage='WAIT';self.at=now;self.event(cues_for(self.case)[1],now)
        elif self.stage=='OBSERVE' and now-self.at>=observe_s(self.case) and self.rows[-1]['ts_ns']-self.rows[self.confirm-1]['ts_ns']>=observe_s(self.case)*10**9:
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
        if verdict and self.case in NEGATIVE:
            if any(v.get('risk') for v in verdict.values()):self.reason='POSSIBLE_TAKEOVER'
            elif verdict[NEW]['screen']=='有效搜索不足':self.reason='INSUFFICIENT_SEARCH'
        if self.reason=='COMPLETE' and self.meta['init_errors']:self.reason='BASELINE_INIT_REJECTED'
        if self.reason=='COMPLETE' and any(r[k+'_state']!='LOCK' or r[k+'_z_m'] is None for k in TAGS for r in [a for a in self.rows if a['phase']=='BASELINE'][-10:]):self.reason='BASELINE_UNSTABLE'
        if self.reason=='COMPLETE' and self.case not in NEGATIVE and self.case in COVER and verdict[NEW]['screen']=='未观测到失锁':self.reason='NO_LOSS_OBSERVED'
        self.meta['automatic_hints']={key:self.rows[-1][key] if self.rows else None for key in ('auto_lost','auto_visible')}
        self.meta.update(state='COMPLETE' if self.reason=='COMPLETE' else 'REVIEW',reason=self.reason,audit=verdict)
        lines=[BUILD+'  '+self.id+'  '+CASES[self.case][0],('模拟输入' if self.meta['simulated'] else '实物输入')+' / '+self.reason,
               '确认后不含按钮所在帧。仅检查算法状态，不代表身份真值或控制许可。']
        for k,v in verdict.items():
            lines.append(f"{NAMES[k]}：{v['screen']}；确认后锁定 {v['post_lock']}/{v['post_frames']}，距离候选 {v['post_candidate']} 帧；恢复帧 {v['restored_frames']}；再失锁 {v['re_losses']} 次；失锁后仅图像锁定 {v['visual_only']} 帧。")
            lines.append(f"操作窗锁定 {v['action_lock']}/{v['action_n']}；距离候选 {v['action_candidate']}；分级 {v['action_zones']}")
            if k==NEW:lines.append(f"全程备用接续 {v['assist_frames']} 帧，最长连续跨度 {v['max_assist_ms']:.0f} ms。")
            if 'active_s' in v:lines.append(f"确认后有效搜索跨度 {v['active_s']:.6f} 秒。")
        (self.path/'本轮小结.txt').write_text('\n'.join(lines),'utf-8-sig')
        save(self.path/'trial.json',self.meta)
